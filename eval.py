import os
import numpy as np
import cv2
import math
import warnings
import csv  # 用于保存表格文件
import sklearn.metrics as skm
from scipy.signal import convolve2d
from skimage.metrics import structural_similarity as ssim

warnings.filterwarnings("ignore")

class Evaluator():
    @classmethod
    def input_check(cls, imgF, imgA=None, imgB=None):
        if imgA is None:
            assert type(imgF) == np.ndarray, 'type error'
            assert len(imgF.shape) == 2, 'dimension error'
        else:
            assert type(imgF) == type(imgA) == type(imgB) == np.ndarray, 'type error'
            assert imgF.shape == imgA.shape == imgB.shape, 'shape error'
            assert len(imgF.shape) == 2, 'dimension error'

    @classmethod
    def EN(cls, img):  # entropy
        cls.input_check(img)
        a = np.uint8(np.round(img)).flatten()
        h = np.bincount(a) / a.shape[0]
        return -sum(h * np.log2(h + (h == 0)))

    @classmethod
    def SD(cls, img):
        cls.input_check(img)
        return np.std(img)

    @classmethod
    def SF(cls, img):
        cls.input_check(img)
        return np.sqrt(np.mean((img[:, 1:] - img[:, :-1]) ** 2) + np.mean((img[1:, :] - img[:-1, :]) ** 2))

    @classmethod
    def AG(cls, img):  # Average gradient
        cls.input_check(img)
        Gx, Gy = np.zeros_like(img), np.zeros_like(img)

        Gx[:, 0] = img[:, 1] - img[:, 0]
        Gx[:, -1] = img[:, -1] - img[:, -2]
        Gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2

        Gy[0, :] = img[1, :] - img[0, :]
        Gy[-1, :] = img[-1, :] - img[-2, :]
        Gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
        return np.mean(np.sqrt((Gx ** 2 + Gy ** 2) / 2))

    @classmethod
    def MI(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return skm.mutual_info_score(image_F.flatten(), image_A.flatten()) + skm.mutual_info_score(image_F.flatten(),
                                                                                                   image_B.flatten())

    @classmethod
    def MSE(cls, image_F, image_A, image_B):  # MSE
        cls.input_check(image_F, image_A, image_B)
        return (np.mean((image_A - image_F) ** 2) + np.mean((image_B - image_F) ** 2)) / 2

    @classmethod
    def CC(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        rAF = np.sum((image_A - np.mean(image_A)) * (image_F - np.mean(image_F))) / np.sqrt(
            (np.sum((image_A - np.mean(image_A)) ** 2)) * (np.sum((image_F - np.mean(image_F)) ** 2)))
        rBF = np.sum((image_B - np.mean(image_B)) * (image_F - np.mean(image_F))) / np.sqrt(
            (np.sum((image_B - np.mean(image_B)) ** 2)) * (np.sum((image_F - np.mean(image_F)) ** 2)))
        return (rAF + rBF) / 2

    # 1.2 Piella’s QW
    @classmethod
    def QW(cls, imF, imA, imB):
        cls.input_check(imF, imA, imB)
        c = 1e-10
        muA, muB, muF = imA.mean(), imB.mean(), imF.mean()
        qAF = (2*muA*muF + c) / (muA**2 + muF**2 + c)
        qBF = (2*muB*muF + c) / (muB**2 + muF**2 + c)
        return (qAF + qBF) / 2.

    # 1.3 MS-SSIM（快速近似：做 3 级下采样 + 高斯窗）
    @classmethod
    def MS_SSIM(cls, imF, imA, imB):
        cls.input_check(imF, imA, imB)
        from skimage.metrics import structural_similarity as ssim
        levels, mssim = 3, []
        for _ in range(levels):
            mssim.append((ssim(imA, imF) + ssim(imB, imF)) / 2.)
            imA = cv2.pyrDown(imA)
            imB = cv2.pyrDown(imB)
            imF = cv2.pyrDown(imF)
        return np.prod(mssim)**(1/levels)
     
    @classmethod
    def PSNR(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return 10 * np.log10(np.max(image_F) ** 2 / cls.MSE(image_F, image_A, image_B))

    @classmethod
    def SCD(cls, image_F, image_A, image_B):  # The sum of the correlations of differences
        cls.input_check(image_F, image_A, image_B)
        imgF_A = image_F - image_A
        imgF_B = image_F - image_B
        corr1 = np.sum((image_A - np.mean(image_A)) * (imgF_B - np.mean(imgF_B))) / np.sqrt(
            (np.sum((image_A - np.mean(image_A)) ** 2)) * (np.sum((imgF_B - np.mean(imgF_B)) ** 2)))
        corr2 = np.sum((image_B - np.mean(image_B)) * (imgF_A - np.mean(imgF_A))) / np.sqrt(
            (np.sum((image_B - np.mean(image_B)) ** 2)) * (np.sum((imgF_A - np.mean(imgF_A)) ** 2)))
        return corr1 + corr2

    @classmethod
    def VIFF(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return cls.compare_viff(image_A, image_F) + cls.compare_viff(image_B, image_F)

    @classmethod
    def compare_viff(cls, ref, dist):  # viff of a pair of pictures
        sigma_nsq = 2
        eps = 1e-10

        num = 0.0
        den = 0.0
        for scale in range(1, 5):

            N = 2 ** (4 - scale + 1) + 1
            sd = N / 5.0

            # Create a Gaussian kernel as MATLAB's
            m, n = [(ss - 1.) / 2. for ss in (N, N)]
            y, x = np.ogrid[-m:m + 1, -n:n + 1]
            h = np.exp(-(x * x + y * y) / (2. * sd * sd))
            h[h < np.finfo(h.dtype).eps * h.max()] = 0
            sumh = h.sum()
            if sumh != 0:
                win = h / sumh

            if scale > 1:
                ref = convolve2d(ref, np.rot90(win, 2), mode='valid')
                dist = convolve2d(dist, np.rot90(win, 2), mode='valid')
                ref = ref[::2, ::2]
                dist = dist[::2, ::2]

            mu1 = convolve2d(ref, np.rot90(win, 2), mode='valid')
            mu2 = convolve2d(dist, np.rot90(win, 2), mode='valid')
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            sigma1_sq = convolve2d(ref * ref, np.rot90(win, 2), mode='valid') - mu1_sq
            sigma2_sq = convolve2d(dist * dist, np.rot90(win, 2), mode='valid') - mu2_sq
            sigma12 = convolve2d(ref * dist, np.rot90(win, 2), mode='valid') - mu1_mu2

            sigma1_sq[sigma1_sq < 0] = 0
            sigma2_sq[sigma2_sq < 0] = 0

            g = sigma12 / (sigma1_sq + eps)
            sv_sq = sigma2_sq - g * sigma12

            g[sigma1_sq < eps] = 0
            sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
            sigma1_sq[sigma1_sq < eps] = 0

            g[sigma2_sq < eps] = 0
            sv_sq[sigma2_sq < eps] = 0

            sv_sq[g < 0] = sigma2_sq[g < 0]
            g[g < 0] = 0
            sv_sq[sv_sq <= eps] = eps

            num += np.sum(np.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)))
            den += np.sum(np.log10(1 + sigma1_sq / sigma_nsq))

        vifp = num / den

        if np.isnan(vifp):
            return 1.0
        else:
            return vifp

    @classmethod
    def Qabf(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        gA, aA = cls.Qabf_getArray(image_A)
        gB, aB = cls.Qabf_getArray(image_B)
        gF, aF = cls.Qabf_getArray(image_F)
        QAF = cls.Qabf_getQabf(aA, gA, aF, gF)
        QBF = cls.Qabf_getQabf(aB, gB, aF, gF)

        # 计算QABF
        deno = np.sum(gA + gB)
        nume = np.sum(np.multiply(QAF, gA) + np.multiply(QBF, gB))
        return nume / deno

    @classmethod
    def Qabf_getArray(cls, img):
        # Sobel Operator Sobel
        h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).astype(np.float32)
        h2 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]).astype(np.float32)
        h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).astype(np.float32)

        SAx = convolve2d(img, h3, mode='same')
        SAy = convolve2d(img, h1, mode='same')
        gA = np.sqrt(np.multiply(SAx, SAx) + np.multiply(SAy, SAy))
        aA = np.zeros_like(img)
        aA[SAx == 0] = math.pi / 2
        aA[SAx != 0] = np.arctan(SAy[SAx != 0] / SAx[SAx != 0])
        return gA, aA

    @classmethod
    def Qabf_getQabf(cls, aA, gA, aF, gF):
        L = 1
        Tg = 0.9994
        kg = -15
        Dg = 0.5
        Ta = 0.9879
        ka = -22
        Da = 0.8
        GAF, AAF, QgAF, QaAF, QAF = np.zeros_like(aA), np.zeros_like(aA), np.zeros_like(aA), np.zeros_like(
            aA), np.zeros_like(aA)
        GAF[gA > gF] = gF[gA > gF] / gA[gA > gF]
        GAF[gA == gF] = gF[gA == gF]
        GAF[gA < gF] = gA[gA < gF] / gF[gA < gF]
        AAF = 1 - np.abs(aA - aF) / (math.pi / 2)
        QgAF = Tg / (1 + np.exp(kg * (GAF - Dg)))
        QaAF = Ta / (1 + np.exp(ka * (AAF - Da)))
        QAF = QgAF * QaAF
        return QAF

    @classmethod
    def SSIM(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return ssim(image_F, image_A) + ssim(image_F, image_B)


def calculate_metrics(modal1_folder, modal2_folder, fusion_folder, fusion_name):
    """
    计算融合结果的各项评价指标，逐个输出前50对，并保存到CSV文件（无转置，无额外逗号）
    """
    # 获取图像文件名
    modal1_files = [f for f in os.listdir(modal1_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    modal2_files = [f for f in os.listdir(modal2_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    fusion_files = [f for f in os.listdir(fusion_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    # 1. 确保文件名匹配（取交集）
    common_files = list(set(modal1_files) & set(modal2_files) & set(fusion_files))
    
    if not common_files:
        raise ValueError("三个文件夹中没有匹配的图像文件")

    # 2. 按文件名中的数字进行排序
    try:
        common_files.sort(key=lambda x: int(os.path.splitext(x)[0]))
    except ValueError:
        print("警告：文件名似乎不全是数字，回退到默认字典序排序")
        common_files.sort()

    # 3. 截取前 50 个文件
    process_limit = 50
    files_to_process = common_files[:process_limit]
    
    print(f"\n找到 {len(common_files)} 对匹配图像，正在处理按数字排序后的前 {len(files_to_process)} 对...")
    print("=" * 130)
    print(f"详细指标数据 ({fusion_name})：")
    
    # 定义表头
    headers = ["Image Name", "EN", "SD", "SF", "MI", "SCD", "VIF", "SSIM", "AG", "CC", "QW", "MS-SSIM"]
    
    # 打印表头
    print(f"{headers[0]:<15} {headers[1]}\t {headers[2]}\t {headers[3]}\t {headers[4]}\t {headers[5]}\t {headers[6]}\t {headers[7]}\t {headers[8]}\t {headers[9]}\t {headers[10]}\t {headers[11]}")
    print("-" * 130)

    # 准备保存到CSV的数据列表
    raw_data = []

    for i, img_name in enumerate(files_to_process):
        modal1_path = os.path.join(modal1_folder, img_name)
        modal2_path = os.path.join(modal2_folder, img_name)
        fusion_path = os.path.join(fusion_folder, img_name)

        modal1 = cv2.imread(modal1_path, cv2.IMREAD_GRAYSCALE)
        modal2 = cv2.imread(modal2_path, cv2.IMREAD_GRAYSCALE)
        fusion = cv2.imread(fusion_path, cv2.IMREAD_GRAYSCALE)

        if modal1 is None or modal2 is None or fusion is None:
            print(f"{img_name:<15} Error: 无法读取图像")
            continue
        if modal1.shape != modal2.shape or modal1.shape != fusion.shape:
            fusion = cv2.resize(fusion, (modal1.shape[1], modal1.shape[0]))
        
        try:
            # 计算指标
            en = Evaluator.EN(fusion)
            sd = Evaluator.SD(fusion)
            sf = Evaluator.SF(fusion)
            mi = Evaluator.MI(fusion, modal1, modal2)
            scd = Evaluator.SCD(fusion, modal1, modal2)
            viff = Evaluator.VIFF(fusion, modal1, modal2)
            ssim_val = Evaluator.SSIM(fusion, modal1, modal2)
            ag = Evaluator.AG(fusion)
            cc = Evaluator.CC(fusion, modal1, modal2)
            qw = Evaluator.QW(fusion, modal1, modal2)
            ms_ssim = Evaluator.MS_SSIM(fusion, modal1, modal2)

            # 控制台输出
            print(f"{img_name:<15} "
                  f"{en:.3f}\t {sd:.3f}\t {sf:.3f}\t {mi:.3f}\t {scd:.3f}\t "
                  f"{viff:.3f}\t {ssim_val:.3f}\t {ag:.3f}\t "
                  f"{cc:.3f}\t {qw:.3f}\t {ms_ssim:.3f}")
            
            # 收集数据 (移除之前的逗号后缀)
            row = [
                img_name, 
                f"{en:.3f}", f"{sd:.3f}", f"{sf:.3f}", f"{mi:.3f}", f"{scd:.3f}",
                f"{viff:.3f}", f"{ssim_val:.3f}", f"{ag:.3f}", f"{cc:.3f}", 
                f"{qw:.3f}", f"{ms_ssim:.3f}"
            ]
            raw_data.append(row)
                  
        except Exception as e:
            print(f"{img_name:<15} Error during calculation: {e}")

    print("=" * 130)

    # ==========================================
    # 正常保存 (无转置)
    # ==========================================
    csv_filename = f"draw/data50/SwinFusion_{fusion_name}_metrics.csv"
    try:
        with open(csv_filename, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(headers) # 写入表头
            writer.writerows(raw_data) # 写入数据行
            
        print(f"数据已保存至文件: {csv_filename}")
    except Exception as e:
        print(f"保存文件失败: {e}")


if __name__ == "__main__":

    # MRI-PET
    modal1_folder = r"test_img/MRI_PET/MRI"
    modal2_folder = r"test_img/MRI_PET/PET"
    fusion_folder = r"test_result/MRI_PET"
    fusion_name = "MRI-PET"

    try:
        calculate_metrics(modal1_folder, modal2_folder, fusion_folder, fusion_name)
    except Exception as e:
        print(f"MRI-PET 处理失败：{str(e)}")

    # MRI-SPECT
    modal1_folder = r"test_img/MRI_SPECT/MRI"
    modal2_folder = r"test_img/MRI_SPECT/SPECT"
    fusion_folder = r"test_result/MRI_SPECT"
    fusion_name = "MRI-SPECT"

    try:
        calculate_metrics(modal1_folder, modal2_folder, fusion_folder, fusion_name)
    except Exception as e:
        print(f"MRI-SPECT 处理失败：{str(e)}")