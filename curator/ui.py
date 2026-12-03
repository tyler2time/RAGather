"""
RAGather — Curator UI (CLI)

Provides command-line interface for source approval.
"""

from rich.console import Console
from rich.table import Table
from rich.prompt import Confirm
import sys
from typing import List

# Ensure we can import from shared
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.schemas import SearchCandidate, ApprovedSource

console = Console()

def approve_sources(candidates: List[SearchCandidate], auto_approve: bool = False) -> List[ApprovedSource]:
    """
    Present search candidates to the user and ask for approval for each.
    If auto_approve is True, all are approved without prompting.
    """
    approved_sources = []
    
    if not candidates:
        console.print("[yellow]No search candidates to approve.[/yellow]")
        return []
    
    console.print("\n[bold cyan]=== Source Approval ===[/bold cyan]")
    
    if auto_approve:
        console.print("[green]Auto-approve is enabled. Approving all candidates automatically.[/green]")
        for c in candidates:
            approved_sources.append(
                ApprovedSource(
                    title=c.title,
                    url=c.url,
                    source_type=c.source_type,
                    approved=True
                )
            )
        return approved_sources
        
    for index, c in enumerate(candidates, 1):
        console.print(f"\n[bold]{index}. {c.title}[/bold]")
        console.print(f"[dim]URL:[/dim] [blue]{c.url}[/blue]")
        console.print(f"[dim]Type:[/dim] {c.source_type.value if hasattr(c.source_type, 'value') else c.source_type} | [dim]Relevance:[/dim] {c.relevance_score:.2f}")
        console.print(f"[dim]Snippet:[/dim] {c.snippet}")
        
        try:
            is_approved = Confirm.ask(f"Approve this source for extraction?", default=True)
            if is_approved:
                approved_sources.append(
                    ApprovedSource(
                        title=c.title,
                        url=c.url,
                        source_type=c.source_type,
                        approved=True
                    )
                )
                console.print("[green]✔ Approved[/green]")
            else:
                console.print("[red]✗ Rejected[/red]")
        except KeyboardInterrupt:
            console.print("\n[yellow]Approval process interrupted by user.[/yellow]")
            break
            
    console.print(f"\n[bold]Total approved:[/bold] {len(approved_sources)} / {len(candidates)}\n")
    return approved_sources
