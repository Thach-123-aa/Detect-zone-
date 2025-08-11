import logging
import sys

def setup_logging(log_file='app.log', level=logging.INFO):
    """
    Cấu hình hệ thống logging cho ứng dụng.
    Log sẽ được ghi ra cả console và một file.
    """
    # Xóa tất cả các handler hiện có để tránh nhân đôi log
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # Cấu hình formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Cấu hình handler cho console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # Cấu hình handler cho file
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)  # Ghi tất cả DEBUG trở lên vào file
    file_handler.setFormatter(formatter)

    # Lấy root logger và thêm các handlers
    logging.basicConfig(
        level=logging.DEBUG,  # Mức độ tối thiểu cho root logger
        handlers=[console_handler, file_handler]
    )
    
    # Đặt mức độ logging cho các thư viện bên ngoài để không làm ngập log
    logging.getLogger('ultralytics').setLevel(logging.WARNING)
    logging.getLogger('deep_sort_realtime').setLevel(logging.WARNING)

    logging.info("✅ Hệ thống logging đã được cấu hình.")