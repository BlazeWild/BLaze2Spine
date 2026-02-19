import logging
import os
import sys
import torch.distributed as dist

# Try importing colorlog for pretty console output, fallback if missing
try:
    import colorlog
except ImportError:
    colorlog = None

def setup_logging(output_dir, log_file="train.log", console_level="INFO"):
    os.makedirs(output_dir, exist_ok=True)
    
    name_base, ext = os.path.splitext(log_file)
    log_path_debug = os.path.join(output_dir, f"{name_base}_debug{ext}")
    log_path_info = os.path.join(output_dir, f"{name_base}_info{ext}")

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers = [] 
    logger.propagate = False

    rank = 0
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
    
    rank_msg = f"[Rank {rank}]" if rank > 0 else ""

    file_fmt = f"[%(asctime)s][%(levelname)s]{rank_msg} %(filename)s:%(lineno)d: %(message)s"
    file_formatter = logging.Formatter(file_fmt, datefmt="%m/%d %H:%M:%S")

    if colorlog:
        console_fmt = (
            f"%(log_color)s%(bold)s[%(levelname)s]%(reset)s "
            f"%(log_color)s[%(asctime)s]{rank_msg} "
            f"[%(filename)s:%(lineno)d]:%(reset)s "
            f"%(message)s"
        )
        console_formatter = colorlog.ColoredFormatter(console_fmt, datefmt="%m/%d %H:%M:%S")
    else:
        console_formatter = file_formatter

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(getattr(logging, console_level.upper()))
    c_handler.setFormatter(console_formatter)
    logger.addHandler(c_handler)

    if rank == 0:
        f_handler_info = logging.FileHandler(log_path_info, mode='a')
        f_handler_info.setLevel(logging.INFO)
        f_handler_info.setFormatter(file_formatter)
        logger.addHandler(f_handler_info)

        f_handler_debug = logging.FileHandler(log_path_debug, mode='a')
        f_handler_debug.setLevel(logging.DEBUG)
        f_handler_debug.setFormatter(file_formatter)
        logger.addHandler(f_handler_debug)
        
        # Log initialization message
        logging.info(f"Logging configured. Debug logs: {log_path_debug}")

    return logger