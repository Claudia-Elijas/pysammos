"""Run Pysammos on a case. Usage: python run_cg.py config.ini"""
import sys
from pysammos.utils.config_loader import load_config
from pysammos.coarse_graining import CoarseGraining
CG = CoarseGraining(**load_config(sys.argv[1]))
CG.run(w_d_user=0.75)
