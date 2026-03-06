"""
main.py — Unified entry point for the Sentiment Analysis System.

This script:
1. Initializes the database and ensures schema is present.
2. Checks for existing data.
3. Bootstraps synthetic data if the database is empty.
4. Starts the FastAPI server and serves the dashboard.
"""

import sys
import time
from pathlib import Path
import uvicorn
try:
    from rich.console import Console
    from rich.panel import Panel
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False

# Local imports
from config import API_HOST, API_PORT, GENERATE_N_POSTS
from storage import get_storage
from pipeline import SentimentPipeline
from data_ingestion import ForumDataGenerator

def print_styled(text, style="default"):
    if HAS_RICH:
        if style == "panel":
            console.print(Panel.fit(text, border_style="cyan"))
        elif style == "title":
            console.print(f"[bold cyan]{text}[/bold cyan]")
        elif style == "success":
            console.print(f"[bold green]{text}[/bold green]")
        elif style == "warning":
            console.print(f"[bold yellow]{text}[/bold yellow]")
        elif style == "error":
            console.print(f"[bold red]{text}[/bold red]")
        elif style == "info":
            console.print(f"[bold blue]{text}[/bold blue]")
        else:
            console.print(text)
    else:
        print(text)

def bootstrap_data():
    """Check if DB has data, if not, generate some."""
    storage = get_storage()
    count = storage.get_total_count()
    
    if count == 0:
        print_styled(f"Database is empty. Bootstrapping with {GENERATE_N_POSTS} synthetic posts...", "warning")
        
        # 1. Generate synthetic posts
        gen = ForumDataGenerator(n_posts=GENERATE_N_POSTS)
        posts = gen.generate()
        
        # 2. Run through pipeline
        pipeline = SentimentPipeline()
        stats = pipeline.run(posts)
        
        print_styled(f"Bootstrapping complete! Processed {stats.total_processed} posts.", "success")
    else:
        print_styled(f"Database contains {count} records. Skipping bootstrap.", "info")

def main():
    if HAS_RICH:
        print_styled("Forum Sentiment Analysis System\nUnified Startup Script", "panel")
    else:
        print("-" * 50)
        print("Forum Sentiment Analysis System - Unified Startup Script")
        print("-" * 50)

    try:
        # Step 1: Ensure Storage & Data
        print_styled("Phase 1: Database & Data Readiness", "warning")
        bootstrap_data()
        
        # Step 2: Start API
        print_styled("\nPhase 2: Starting API Server", "warning")
        print_styled(f"URL: http://localhost:{API_PORT}/dashboard", "info")
        
        uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=False)
        
    except KeyboardInterrupt:
        print_styled("\nShutdown requested by user.", "error")
    except Exception as e:
        print_styled(f"\nStartup failed: {e}", "error")
        sys.exit(1)

if __name__ == "__main__":
    main()
