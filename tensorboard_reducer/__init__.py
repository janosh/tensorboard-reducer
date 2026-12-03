"""Reduce multiple TensorBoard runs to new event (or CSV, JSON, Excel) files."""

from importlib.metadata import version

from tensorboard_reducer.load import load_tb_events
from tensorboard_reducer.main import main
from tensorboard_reducer.reduce import reduce_events
from tensorboard_reducer.write import write_data_file, write_tb_events

__version__ = version("tensorboard-reducer")
