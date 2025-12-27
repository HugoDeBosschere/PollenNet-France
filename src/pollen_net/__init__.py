# src/pollen_net/__init__.py

# 1. Expose the Model
from .PollenNet import PollenNet

# 2. Expose Data Tools
from .dataset import get_data_loaders

# 3. Expose Visualization Tools
from .visualization import (
    plot_metrics, 
    plot_confusion_matrix, 
    plot_roc_curves
)

# 4. Define Package Metadata
__version__ = "1.0.0"
__author__ = "Hugo De Bosschere"