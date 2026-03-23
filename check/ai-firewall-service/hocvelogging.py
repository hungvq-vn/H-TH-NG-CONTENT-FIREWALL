import logging

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                    logging.StreamHandler(), # In ra màn hình (Terminal thường tự hiểu UTF-8)
                    logging.FileHandler("hocthu.txt", mode='a', encoding='utf-8') # Lưu file BẮT BUỘC phải có utf-8
                    ]
                  )

# %(asctime)s : Thời gian (2023-10-25 14:30:00)
# %(levelname)s: Mức độ (INFO, ERROR...)
# %(message)s : Nội dung muốn nói


x=2 
logging.debug(f'Giá trị của x là: {x}') 
logging.info('Chương trình đã bắt đầu chạy rồi')
logging.error('Có lỗi xảy ra nè!')
logging.warning('Cảnh báo nha!') 