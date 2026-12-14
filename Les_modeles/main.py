"""Point d'entrée en ligne de commande.

Exemples :
    python main.py extract     # med.tar.gz -> documents/
    python main.py index       # documents/ -> output/
    python main.py evaluate    # classement + métriques + courbes + gain (%)
    python main.py ltr         # modèles Learning to Rank (pointwise/pairwise/listwise)
    python main.py all         # extraction + indexation
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ir_search.config import Paths  # noqa: E402
from ir_search.pipeline import (  # noqa: E402
    run_extraction,
    run_indexing,
    run_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline d'indexation MED")
    parser.add_argument("step", choices=["extract", "index", "evaluate", "ltr", "all"])
    parser.add_argument(
        "--root", type=Path, default=Paths().root,
        help="dossier racine contenant med.tar.gz / documents / output",
    )
    parser.add_argument("--models", nargs="+", help="modèles à évaluer (défaut : tous)")
    parser.add_argument("--baseline", help="modèle de référence pour le gain (%%)")
    parser.add_argument("--pr-query", type=int, default=1,
                        help="requête dont on trace la courbe P–R (défaut : 1)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    paths = Paths(root=args.root)

    if args.step in ("extract", "all"):
        run_extraction(paths)
    if args.step in ("index", "all"):
        run_indexing(paths)
    if args.step == "evaluate":
        run_evaluation(paths, args.models, args.baseline, args.pr_query)
    if args.step == "ltr":
        from ir_search.ranking_models.experiment import run_ltr

        run_ltr(paths)


if __name__ == "__main__":
    main()
