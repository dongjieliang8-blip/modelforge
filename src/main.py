"""ModelForge - Multi-agent ML model training pipeline."""
import asyncio
import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from .config import Config
from .agents.explorer import ExplorerAgent
from .agents.engineer import EngineerAgent
from .agents.selector import SelectorAgent
from .agents.trainer import TrainerAgent
from .agents.inspector import InspectorAgent

console = Console()


class ModelForgePipeline:
    def __init__(self, config: Config):
        self.config = config
        self.explorer = ExplorerAgent(config)
        self.engineer = EngineerAgent(config)
        self.selector = SelectorAgent(config)
        self.trainer = TrainerAgent(config)
        self.inspector = InspectorAgent(config)

    async def run(self, target_path: str, requirements: str = "", output: str = "modelforge_report.json"):
        console.print(Panel("[bold cyan]ModelForge Pipeline[/bold cyan]", title="ML Model Training Automation"))

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Reading dataset...", total=None)

            # Collect dataset info
            target = Path(target_path)
            if target.is_file():
                data_description = target.read_text(encoding="utf-8")
            else:
                files = []
                for f in target.rglob("*"):
                    if f.is_file() and f.suffix in (".py", ".csv", ".json", ".yaml", ".yml", ".txt", ".ipynb"):
                        try:
                            content = f.read_text(encoding="utf-8")[:3000]
                            files.append(f"--- {f.relative_to(target)} ---\n{content}")
                        except Exception:
                            pass
                data_description = "\n\n".join(files[:20])

            # Agent 1: Explore
            progress.update(task, description="[cyan]Agent 1/5: Exploring dataset...[/cyan]")
            exploration = await self.explorer.explore(data_description)
            progress.update(task, description="[green]Agent 1/5: Dataset explored[/green]")

            # Agent 2: Engineer features
            progress.update(task, description="[cyan]Agent 2/5: Engineering features...[/cyan]")
            feature_pipeline = await self.engineer.generate_features(exploration, requirements)
            progress.update(task, description="[green]Agent 2/5: Features engineered[/green]")

            # Agent 3: Select features
            progress.update(task, description="[cyan]Agent 3/5: Selecting features...[/cyan]")
            selection = await self.selector.select_features(exploration, feature_pipeline, requirements)
            progress.update(task, description="[green]Agent 3/5: Features selected[/green]")

            # Agent 4: Train models
            progress.update(task, description="[cyan]Agent 4/5: Training models...[/cyan]")
            training = await self.trainer.train_models(exploration, feature_pipeline, selection, requirements)
            progress.update(task, description="[green]Agent 4/5: Models trained[/green]")

            # Agent 5: Inspect model
            progress.update(task, description="[cyan]Agent 5/5: Inspecting model...[/cyan]")
            inspection = await self.inspector.inspect_model(exploration, training, feature_pipeline, requirements)
            progress.update(task, description="[green]Agent 5/5: Model inspected[/green]")

        final = {
            "pipeline": "ModelForge",
            "exploration": exploration,
            "feature_pipeline": feature_pipeline,
            "feature_selection": selection,
            "training": training,
            "inspection": inspection,
        }
        Path(output).write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")

        table = Table(title="ModelForge Summary")
        table.add_column("Stage", style="cyan")
        table.add_column("Status", style="green")
        table.add_row("1. Explorer", "Dataset analyzed")
        table.add_row("2. Engineer", "Features generated")
        table.add_row("3. Selector", "Features selected")
        table.add_row("4. Trainer", "Models trained")
        table.add_row("5. Inspector", "Model inspected")
        if "final_report" in inspection:
            table.add_row("Best Model", inspection["final_report"].get("model_summary", "N/A")[:60])
        console.print(table)
        console.print(f"\n[bold green]Report saved to {output}[/bold green]")


@click.group()
def cli():
    pass


@cli.command()
@click.argument("target_path")
@click.option("--requirements", "-r", default="", help="Additional requirements")
@click.option("--output", "-o", default="modelforge_report.json", help="Output file")
def run(target_path, requirements, output):
    """Run full ML pipeline from data to deployed model."""
    config = Config()
    if not config.api_key:
        console.print("[red]Error: MIMO_API_KEY not set.[/red]")
        sys.exit(1)
    pipeline = ModelForgePipeline(config)
    asyncio.run(pipeline.run(target_path, requirements, output))


if __name__ == "__main__":
    cli()
