"""Learning to Rank : une approche par fichier, mêmes méthodes fit / predict."""

from .listwise import LambdaMART
from .pairwise import RankSVM
from .pointwise import PointwiseLogistic

LTR_FACTORIES = {
    "ltr_pointwise": PointwiseLogistic,
    "ltr_pairwise": RankSVM,
    "ltr_listwise": LambdaMART,
}
