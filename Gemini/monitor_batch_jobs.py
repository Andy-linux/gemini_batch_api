import argparse
import time
from datetime import datetime, timezone
from typing import List, Dict, Optional

# Google SDK
from google import genai
from google.genai.types import JobState, HttpOptions

# Rich UI
from rich.live import Live
from rich.table import Table
from rich.console import Console
from rich import box
from rich.panel import Panel


class BatchJobMonitor:
    """批量任务监控器 (自动计算总数 & 全中文界面版)"""

    def __init__(self, project_id: str, location: str = "us-central1"):
        self.project_id = project_id
        self.location = location
        self.console = Console()

        self.client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            http_options=HttpOptions(api_version="v1"),
        )

        self.completed_states = {
            JobState.JOB_STATE_SUCCEEDED,
            JobState.JOB_STATE_FAILED,
            JobState.JOB_STATE_CANCELLED,
            JobState.JOB_STATE_PAUSED,
        }

    def _parse_time(self, t):
        if not t:
            return None
        if isinstance(t, str):
            return datetime.fromisoformat(t.replace("Z", "+00:00"))
        if hasattr(t, "tzinfo"):
            return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
        return t

    def format_time_display(self, dt_obj) -> str:
        if not dt_obj:
            return "-"
        return self._parse_time(dt_obj).astimezone().strftime("%Y-%m-%d %H:%M:%S")

    def format_duration(self, start_time, end_time=None, state=None) -> str:
        start_dt = self._parse_time(start_time)
        end_dt = self._parse_time(end_time)

        if not start_dt:
            return "-"
        if not end_dt:
            if state in self.completed_states:
                return "-"
            end_dt = datetime.now(timezone.utc)

        duration = end_dt - start_dt
        total_seconds = int(duration.total_seconds())

        if total_seconds < 60:
            return f"{total_seconds}秒"
        m, s = divmod(total_seconds, 60)
        if total_seconds < 3600:
            return f"{m}分 {s}秒"
        h, m = divmod(total_seconds, 3600)
        m //= 60
        return f"{h}小时 {m}分"

    def get_status_display(self, state: JobState) -> tuple:
        status_map = {
            JobState.JOB_STATE_RUNNING: ("🔄进行中(Running)", "blue"),
            JobState.JOB_STATE_SUCCEEDED: ("✅已完成(Succeeded)", "bold green"),
            JobState.JOB_STATE_FAILED: ("❌失败(Failed)", "bold red"),
            JobState.JOB_STATE_CANCELLED: ("⏹️已取消(Cancelled)", "bold red"),
            JobState.JOB_STATE_PAUSED: ("⏸️已暂停(Paused)", "yellow"),
            JobState.JOB_STATE_PENDING: ("⏳等待中(Pending)", "dim white"),
            JobState.JOB_STATE_QUEUED: ("🕒排队中(Queued)", "dim cyan"),
        }
        return status_map.get(state, (f"未知状态 ({state})", "dim white"))

    def _generate_progress_bar(self, completed, failed, total, width=25):
        """生成带颜色的字符进度条"""
        if total <= 0:
            return ""

        # 计算比例
        comp_ratio = completed / total
        fail_ratio = failed / total

        comp_chars = int(comp_ratio * width)
        fail_chars = int(fail_ratio * width)
        remain_chars = width - comp_chars - fail_chars

        if remain_chars < 0:
            remain_chars = 0

        bar = ""
        # 绿色代表成功，红色代表失败，灰色代表剩余
        if comp_chars > 0:
            bar += f"[green]{'━' * comp_chars}[/green]"
        if fail_chars > 0:
            bar += f"[red]{'━' * fail_chars}[/red]"
        if remain_chars > 0:
            bar += f"[dim white]{'━' * remain_chars}[/dim white]"

        return bar

    def create_job_table(self, job_data: Dict) -> Table:
        """创建任务详情表 (全中文)"""
        job_name = job_data.get("display_name") or "Unknown"

        table = Table(
            title=f"📋 任务监控: [bold cyan]{job_name}[/bold cyan]",
            box=box.ROUNDED,
            expand=True,
        )

        table.add_column("监控指标", style="dim", ratio=1)
        table.add_column("详细信息", ratio=3)

        # 1. 基础信息
        state = job_data.get("state")
        st_text, st_style = self.get_status_display(state)
        dur = self.format_duration(
            job_data.get("start_time"), job_data.get("end_time"), state
        )

        grid_info = Table.grid(padding=(0, 2))
        grid_info.add_column(style="cyan bold", width=10)
        grid_info.add_column()

        grid_info.add_row("当前状态", f"[{st_style}]{st_text}[/{st_style}]")
        grid_info.add_row("运行时长", f"⏱️  {dur}")
        grid_info.add_row(
            "开始时间", self.format_time_display(job_data.get("start_time"))
        )
        if job_data.get("end_time"):
            grid_info.add_row(
                "结束时间", self.format_time_display(job_data.get("end_time"))
            )

        table.add_row("基础信息", grid_info)
        table.add_section()

        # 2. 统计与进度 (自动计算 Total)
        if "completion_stats" in job_data and job_data["completion_stats"]:
            stats = job_data["completion_stats"]

            # 安全获取数据 (处理 NoneType)
            c = getattr(stats, "successful_count", 0) or 0
            f = getattr(stats, "failed_count", 0) or 0
            i = getattr(stats, "incomplete_count", 0) or 0

            # 核心逻辑：自动计算总数
            total = c + f + i
            processed = c + f

            stats_grid = Table.grid(padding=(0, 2))
            stats_grid.add_column()

            if total > 0:
                bar = self._generate_progress_bar(c, f, total)
                pct = (processed / total) * 100
                if pct > 100:
                    pct = 100

                stats_grid.add_row(f"整体进度: {bar} [bold]{pct:.1f}%[/bold]")

                # 详细拆解
                detail_str = f"[green]✔ 成功: {c}[/green]   [red]✖ 失败: {f}[/red]   [dim]⏳ 剩余: {i}[/dim]   (总计: {total})"
                stats_grid.add_row(detail_str)
            else:
                # 极少数情况下 total 为 0 (比如任务刚创建还没分发)
                stats_grid.add_row("⏳ 正在初始化统计数据...")

            table.add_row("执行统计", stats_grid)

        # 3. 错误信息
        if "error" in job_data and job_data["error"]:
            table.add_section()
            err = job_data["error"]
            msg = getattr(err, "message", str(err))
            table.add_row("❌ 错误报错", f"[red]{msg}[/red]")

        # 4. 输出位置
        if "output_info" in job_data and job_data["output_info"]:
            out = job_data["output_info"]
            gcs_dir = getattr(out, "gcs_output_directory", None)
            bq_out = getattr(out, "bigquery_output_table", None)

            out_str = "-"
            if gcs_dir:
                out_str = f"GCS: [blue underline]{gcs_dir}[/blue underline]"
            elif bq_out:
                out_str = f"BigQuery: [blue underline]{bq_out}[/blue underline]"

            table.add_section()
            table.add_row("📂 输出位置", out_str)

        return table

    def create_jobs_overview_table(self, jobs_data: List[Dict]) -> Table:
        """多任务概览表 (中文)"""
        table = Table(title="Vertex AI 批量任务概览", box=box.SIMPLE_HEAD, expand=True)

        table.add_column("任务名称", style="white bold")
        table.add_column("状态", width=14)
        table.add_column("进度 (成功/总数)", justify="center")
        table.add_column("耗时", justify="right")
        table.add_column("开始时间", style="dim", justify="right")

        for job in jobs_data:
            full_name = job.get("name", "")
            short_id = full_name.split("/")[-1] if "/" in full_name else full_name
            disp_name = job.get("display_name", "No Name")

            state = job.get("state")
            st_text, st_style = self.get_status_display(state)

            # 简化显示状态，去掉英文括号内容以节省空间
            st_text_short = st_text.split(" ")[1] if " " in st_text else st_text

            start_t = job.get("start_time")
            end_t = job.get("end_time")
            duration = self.format_duration(start_t, end_t, state)
            # 简化耗时显示
            duration = (
                duration.replace("小时", "h")
                .replace("分", "m")
                .replace("秒", "s")
                .replace(" ", "")
            )

            start_str = self._parse_time(start_t).strftime("%H:%M") if start_t else "-"

            # 统计处理
            stats_str = "-"
            if "completion_stats" in job and job["completion_stats"]:
                stats = job["completion_stats"]
                c = getattr(stats, "successful_count", 0) or 0
                f = getattr(stats, "failed_count", 0) or 0
                i = getattr(stats, "incomplete_count", 0) or 0
                total = c + f + i

                if total > 0:
                    color = "green" if f == 0 else "yellow"
                    stats_str = f"[{color}]{c}[/{color}] / {total}"
                else:
                    stats_str = "Wait..."

            table.add_row(
                f"{disp_name}\n[dim text]{short_id}[/dim text]",
                f"[{st_style}]{st_text_short}[/{st_style}]",
                stats_str,
                duration,
                start_str,
            )

        return table

    def _fetch_job_data(self, job):
        return {
            "name": job.name,
            "display_name": job.display_name,
            "state": job.state,
            "start_time": job.start_time,
            "end_time": job.end_time,
            "output_info": getattr(job, "output_info", None),
            "error": getattr(job, "error", None),
            "completion_stats": getattr(job, "completion_stats", None),
        }

    def monitor_single_job(self, job_name: str, interval: int = 10):
        self.console.print(f"🔎 正在监控任务: [cyan]{job_name}[/cyan]...")
        try:
            with Live(refresh_per_second=4) as live:
                while True:
                    job = self.client.batches.get(name=job_name)
                    data = self._fetch_job_data(job)
                    live.update(self.create_job_table(data))

                    if job.state in self.completed_states:
                        live.update(self.create_job_table(data))
                        self.console.print("\n")
                        if job.state == JobState.JOB_STATE_SUCCEEDED:
                            self.console.print(
                                Panel(
                                    "[bold green]✨ 任务执行成功[/bold green]",
                                    expand=False,
                                )
                            )
                        else:
                            self.console.print(
                                Panel(
                                    f"[bold red]🚫 任务结束: {job.state}[/bold red]",
                                    expand=False,
                                )
                            )
                        break
                    time.sleep(interval)
        except Exception as e:
            self.console.print(f"[red]监控出错: {e}[/red]")

    def monitor_multiple_jobs(self, job_names: List[str], interval: int = 10):
        self.console.print(f"🔎 开始监控 {len(job_names)} 个任务...")
        try:
            with Live(refresh_per_second=4) as live:
                while True:
                    jobs_data = []
                    all_done = True
                    for name in job_names:
                        try:
                            job = self.client.batches.get(name=name)
                            jobs_data.append(self._fetch_job_data(job))
                            if job.state not in self.completed_states:
                                all_done = False
                        except Exception:
                            pass  # 忽略临时网络错误

                    live.update(self.create_jobs_overview_table(jobs_data))

                    if all_done and jobs_data:
                        self.console.print(
                            "\n[bold green]✨ 所有监控任务均已结束[/bold green]"
                        )
                        break
                    time.sleep(interval)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]已停止监控[/yellow]")

    def list_jobs(self, limit: int):
        with self.console.status("[bold green]正在获取最近的任务列表...[/bold green]"):
            try:
                jobs_iter = self.client.batches.list(config={"page_size": limit})
                jobs_data = []
                count = 0
                for job in jobs_iter:
                    jobs_data.append(self._fetch_job_data(job))
                    count += 1
                    if count >= limit:
                        break

                if not jobs_data:
                    self.console.print("[yellow]未找到最近的任务[/yellow]")
                else:
                    self.console.print(self.create_jobs_overview_table(jobs_data))
            except Exception as e:
                self.console.print(f"[red]列表获取失败: {e}[/red]")


def main():
    parser = argparse.ArgumentParser(description="Vertex AI 批量任务监控工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--job_name", "-j", help="任务资源名称 (Resource Name)")
    group.add_argument(
        "--job_names", "-jn", nargs="+", help="多个任务资源名称 (空格分隔)"
    )
    group.add_argument("--list", "-ls", action="store_true", help="列出最近的任务")

    parser.add_argument("--project", "-p", required=True, help="GCP 项目 ID")
    parser.add_argument(
        "--location", "-l", default="us-central1", help="GCP 区域 (Region)"
    )
    parser.add_argument("--interval", "-i", type=int, default=10, help="刷新间隔 (秒)")
    # 已移除 --total 参数，因为会自动计算

    args = parser.parse_args()
    monitor = BatchJobMonitor(args.project, args.location)

    if args.list:
        monitor.list_jobs(10)
    elif args.job_name:
        monitor.monitor_single_job(args.job_name, args.interval)
    elif args.job_names:
        monitor.monitor_multiple_jobs(args.job_names, args.interval)


if __name__ == "__main__":
    main()
