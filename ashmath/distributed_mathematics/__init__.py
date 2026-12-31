"""Parallel and distributed mathematics: how much faster many processors can be, plans for them, a simulated cluster, and large problems that are split into parts."""

from .speedups import amdahl_speedup, gustafson_speedup, serial_fraction, fit_scaling, ScalingLaw
from .tasks import TaskGraph, Schedule
from .combining import parallel_reduce, parallel_scan, parallel_monte_carlo
from .clusters import Cluster, ClusterRun, ClusterProcess
from .cluster_algebra import distributed_product, distributed_conjugate_gradient, communication_bound
from .splitting import split_graph, GraphSplit, SchwarzPreconditioner, schwarz_solve, schur_solve
from .slices_of_time import parareal, PararealRun
from .agreement import consensus, gossip, ConsensusRun

__all__ = ["amdahl_speedup", "gustafson_speedup", "serial_fraction", "fit_scaling", "ScalingLaw", "TaskGraph", "Schedule", "parallel_reduce", "parallel_scan",
           "parallel_monte_carlo", "Cluster", "ClusterRun", "ClusterProcess", "distributed_product", "distributed_conjugate_gradient", "communication_bound", "split_graph",
           "GraphSplit", "SchwarzPreconditioner", "schwarz_solve", "schur_solve", "parareal", "PararealRun", "consensus", "gossip", "ConsensusRun"]
