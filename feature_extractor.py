import cv2
import numpy as np
from scipy import fftpack, signal
from scipy.stats import skew, kurtosis
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
import pywt
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class MultiModalFeatureExtractor:
    
    def __init__(self, use_rgb=True, use_freq=True, use_texture=True, 
                 use_noise=True, use_edge=True):
        self.use_rgb = use_rgb
        self.use_freq = use_freq
        self.use_texture = use_texture
        self.use_noise = use_noise
        self.use_edge = use_edge
        
        self.scaler = StandardScaler()
        self.feature_names = []
    
    @staticmethod
    def _sanitize_array(values) -> np.ndarray:
        arr = np.array(values, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    
    def extract_all_features(self, image: np.ndarray, 
                            mask: np.ndarray = None) -> np.ndarray:
        features = []
        
        if self.use_rgb:
            rgb_feat = self.extract_rgb_features(image)
            features.append(rgb_feat)
        
        if self.use_freq:
            freq_feat = self.extract_frequency_features(image)
            features.append(freq_feat)
        
        if self.use_texture:
            texture_feat = self.extract_texture_features(image)
            features.append(texture_feat)
        
        if self.use_noise:
            noise_feat = self.extract_noise_features(image)
            features.append(noise_feat)
        
        if self.use_edge:
            edge_feat = self.extract_edge_features(image)
            features.append(edge_feat)
        
        if not features:
            return np.zeros(0, dtype=np.float32)
        
        feature_vector = np.concatenate(features)
        return np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
    
    def extract_rgb_features(self, image: np.ndarray) -> np.ndarray:
        features = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        for channel in [image, hsv, lab]:
            for i in range(3):
                ch = channel[:, :, i]
                features.extend([
                    np.mean(ch),
                    np.std(ch),
                    skew(ch.flatten()),
                    kurtosis(ch.flatten())
                ])
        
        for i in range(3):
            hist = cv2.calcHist([image], [i], None, [16], [0, 256])
            features.extend(hist.flatten() / hist.sum())
        
        glcm = graycomatrix(gray, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], 
                           levels=256, symmetric=True, normed=True)
        for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
            features.extend(graycoprops(glcm, prop).flatten())
        
        return np.array(features, dtype=np.float32)
    
    def extract_frequency_features(self, image: np.ndarray) -> np.ndarray:
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        dct_features = self._extract_dct_features(gray)
        features.extend(dct_features)
        
        dwt_features = self._extract_dwt_features(gray)
        features.extend(dwt_features)
        
        fft_features = self._extract_fft_features(gray)
        features.extend(fft_features)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_dct_features(self, gray: np.ndarray, block_size: int = 8) -> List[float]:
        features = []
        
        h, w = gray.shape
        h_blocks = h // block_size
        w_blocks = w // block_size
        
        dct_coeffs = []
        for i in range(h_blocks):
            for j in range(w_blocks):
                block = gray[i*block_size:(i+1)*block_size, 
                           j*block_size:(j+1)*block_size].astype(np.float32)
                dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
                dct_coeffs.append(dct_block.flatten())
        
        dct_coeffs = np.array(dct_coeffs)
        
        features.extend([
            np.mean(dct_coeffs),
            np.std(dct_coeffs),
            np.median(dct_coeffs),
            skew(dct_coeffs.flatten()),
            kurtosis(dct_coeffs.flatten())
        ])
        
        dc_coeffs = dct_coeffs[:, 0]
        features.extend([
            np.mean(dc_coeffs),
            np.std(dc_coeffs),
            np.max(dc_coeffs) - np.min(dc_coeffs)
        ])
        
        ac_coeffs = dct_coeffs[:, 1:]
        features.extend([
            np.mean(ac_coeffs),
            np.std(ac_coeffs),
            np.percentile(ac_coeffs, 95)
        ])
        
        return features
    
    def _extract_dwt_features(self, gray: np.ndarray) -> List[float]:
        features = []
        
        coeffs = pywt.wavedec2(gray, 'db4', level=3)
        
        for level_coeffs in coeffs:
            if isinstance(level_coeffs, tuple):
                for subband in level_coeffs:
                    features.extend([
                        np.mean(np.abs(subband)),
                        np.std(subband),
                        np.median(np.abs(subband)),
                        np.percentile(np.abs(subband), 95)
                    ])
            else:
                features.extend([
                    np.mean(np.abs(level_coeffs)),
                    np.std(level_coeffs),
                    np.median(np.abs(level_coeffs))
                ])
        
        return features
    
    def _extract_fft_features(self, gray: np.ndarray) -> List[float]:
        features = []
        
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.median(magnitude),
            skew(magnitude.flatten()),
            kurtosis(magnitude.flatten())
        ])
        
        h, w = magnitude.shape
        center_y, center_x = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        radius = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        
        for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
            mask = radius < (r * min(h, w) / 2)
            features.append(np.mean(magnitude[mask]))
        
        return features
    
    def extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        lbp_features = self._extract_lbp_features(gray)
        features.extend(lbp_features)
        
        gabor_features = self._extract_gabor_features(gray)
        features.extend(gabor_features)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_lbp_features(self, gray: np.ndarray) -> List[float]:
        features = []
        
        for radius in [1, 2, 3]:
            n_points = 8 * radius
            lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
            
            hist, _ = np.histogram(lbp.flatten(), bins=n_points+2, 
                                  range=(0, n_points+2), density=True)
            features.extend(hist)
        
        return features
    
    def _extract_gabor_features(self, gray: np.ndarray) -> List[float]:
        features = []
        
        for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
            for frequency in [0.1, 0.2, 0.3]:
                kernel = cv2.getGaborKernel((21, 21), 5, theta, 10*frequency, 0.5)
                filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
                
                features.extend([
                    np.mean(np.abs(filtered)),
                    np.std(filtered),
                    np.percentile(np.abs(filtered), 95)
                ])
        
        return features
    
    def extract_noise_features(self, image: np.ndarray) -> np.ndarray:
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        
        srm_features = self._extract_srm_features(gray)
        features.extend(srm_features)
        
        highpass_features = self._extract_highpass_features(gray)
        features.extend(highpass_features)
        
        noise_variance = self._estimate_noise_variance(gray)
        features.append(noise_variance)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_srm_features(self, gray: np.ndarray) -> List[float]:
        features = []
        
        kernels = [
            np.array([[-1, 2, -1]]),
            np.array([[-1], [2], [-1]]),
            np.array([[-1, 2, -2, 2, -1]]) / 2,
        ]
        
        for kernel in kernels:
            residual = cv2.filter2D(gray, -1, kernel)
            features.extend([
                np.mean(np.abs(residual)),
                np.std(residual),
                np.percentile(np.abs(residual), 95),
                skew(residual.flatten()),
                kurtosis(residual.flatten())
            ])
        
        return features
    
    def _extract_highpass_features(self, gray: np.ndarray) -> List[float]:
        features = []
        
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        features.extend([
            np.mean(np.abs(laplacian)),
            np.std(laplacian),
            np.var(laplacian)
        ])
        
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        
        for sobel in [sobel_x, sobel_y]:
            features.extend([
                np.mean(np.abs(sobel)),
                np.std(sobel)
            ])
        
        return features
    
    def _estimate_noise_variance(self, gray: np.ndarray) -> float:
        kernel = np.array([[-1, 2, -1]])
        noise = cv2.filter2D(gray, -1, kernel)
        
        sigma = np.median(np.abs(noise - np.median(noise))) / 0.6745
        return sigma
    
    def extract_edge_features(self, image: np.ndarray) -> np.ndarray:
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        block_features = self._detect_jpeg_blocking(gray)
        features.extend(block_features)
        
        double_quant_features = self._detect_double_quantization(gray)
        features.extend(double_quant_features)
        
        edge_discontinuity = self._detect_edge_discontinuity(gray)
        features.extend(edge_discontinuity)
        
        return np.array(features, dtype=np.float32)
    
    def _detect_jpeg_blocking(self, gray: np.ndarray, block_size: int = 8) -> List[float]:
        features = []
        
        h, w = gray.shape
        
        vertical_diffs = []
        for i in range(block_size, h, block_size):
            diff = np.abs(gray[i, :] - gray[i-1, :])
            vertical_diffs.extend(diff)
        
        horizontal_diffs = []
        for j in range(block_size, w, block_size):
            diff = np.abs(gray[:, j] - gray[:, j-1])
            horizontal_diffs.extend(diff)
        
        all_vertical_diffs = []
        for i in range(1, h):
            if i % block_size != 0:
                all_vertical_diffs.extend(np.abs(gray[i, :] - gray[i-1, :]))
        
        features.extend([
            np.mean(vertical_diffs) if vertical_diffs else 0,
            np.mean(horizontal_diffs) if horizontal_diffs else 0,
            np.mean(vertical_diffs) / (np.mean(all_vertical_diffs) + 1e-6) if all_vertical_diffs else 0,
            np.std(vertical_diffs) if vertical_diffs else 0
        ])
        
        return features
    
    def _detect_double_quantization(self, gray: np.ndarray) -> List[float]:
        features = []
        
        h, w = gray.shape
        block_size = 8
        h_blocks = h // block_size
        w_blocks = w // block_size
        
        dct_coeffs = []
        for i in range(h_blocks):
            for j in range(w_blocks):
                block = gray[i*block_size:(i+1)*block_size,
                           j*block_size:(j+1)*block_size].astype(np.float32)
                dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
                dct_coeffs.extend(dct_block.flatten())
        
        dct_coeffs = np.array(dct_coeffs)
        
        hist, bins = np.histogram(dct_coeffs, bins=100, range=(-50, 50))
        
        hist_fft = np.abs(np.fft.fft(hist))
        
        features.extend([
            np.mean(hist_fft[1:10]),
            np.max(hist_fft[1:10]),
            np.std(hist)
        ])
        
        return features
    
    def _detect_edge_discontinuity(self, gray: np.ndarray) -> List[float]:
        features = []
        
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        
        edge_density = np.sum(edges > 0) / edges.size
        features.append(edge_density)
        
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        angles = np.arctan2(grad_y, grad_x)
        
        hist, _ = np.histogram(angles[edges > 0], bins=8, range=(-np.pi, np.pi))
        features.extend(hist / (np.sum(hist) + 1e-6))
        
        return features
    
    def get_feature_dim(self) -> int:
        dummy_image = np.zeros((256, 256, 3), dtype=np.uint8)
        features = self.extract_all_features(dummy_image)
        return len(features)
    
    def get_feature_names(self) -> List[str]:
        names = []
        if self.use_rgb:
            names.extend(['RGB_features'] * 100)
        if self.use_freq:
            names.extend(['Freq_features'] * 80)
        if self.use_texture:
            names.extend(['Texture_features'] * 100)
        if self.use_noise:
            names.extend(['Noise_features'] * 30)
        if self.use_edge:
            names.extend(['Edge_features'] * 15)
        return names


if __name__ == '__main__':
    extractor = MultiModalFeatureExtractor()
    
    test_image = np.random.randint(0, 255, (448, 448, 3), dtype=np.uint8)
    features = extractor.extract_all_features(test_image)
