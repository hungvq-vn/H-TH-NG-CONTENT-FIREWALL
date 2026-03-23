import logging 

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s',
                    handlers=[
                    logging.StreamHandler(), 
                    logging.FileHandler("lambaitapthu.txt", mode='a', encoding='utf-8') 
                    ] )

# %(asctime)s : Thời gian (2023-10-25 14:30:00)
# %(levelname)s: Mức độ (INFO, ERROR...)
# %(message)s : Nội dung muốn nói
# %(name)s : Tên file đang chạy (giúp biết lỗi từ file nào) 

logger = logging.getLogger(__name__) # dùng cái này để biết nếu lỗi thì lỗi file nào 

sotienhienco= 5000 # Giả sử tài khoản hiện có 5000 VND , và nó nằm ngoài hàm rút tiền

def rut_tien(sotienrut):
    # Khai báo muốn dùng biến ở ngoài hàm
    global sotienhienco
    logger.debug(f'Yêu cầu rút tiền: {sotienrut} VND')
    if sotienrut <= 0  :
        logger.error(f"Số tiền muốn rút {sotienrut} phải lớn hơn 0")
    elif sotienrut > sotienhienco:
        logger.warning(f"Số tiền muốn rút {sotienrut} vượt quá số dư hiện có")
    else :
        sotienhienco -= sotienrut
        logger.info(f"Rút tiền thành công: {sotienrut} VND . Còn lại trong tài khoản: {sotienhienco} VND") 
#------------------------ test thử ------------------------


print ("----------------------------------------------------------")
print("\nBắt đầu rút tiền thử ...") 
rut_tien(10)
rut_tien(-5)
rut_tien(6000)
rut_tien(2000)
