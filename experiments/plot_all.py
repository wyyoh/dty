"""Generate all paper figures from CSV results."""

from __future__ import annotations

from src.plotting import plot_all_figures


def main() -> list:
    """Generate and print all figure paths."""

    figure_paths = plot_all_figures()
    for figure_path in figure_paths:
        print(figure_path)
    return figure_paths


if __name__ == "__main__":
    main()
