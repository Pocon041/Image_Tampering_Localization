import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class ForgeryClassifier:
    
    def __init__(self, model_type: str = 'rf'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        self._init_model()
    
    def _init_model(self):
        if self.model_type == 'svm':
            self.model = SVC(
                C=10.0,
                kernel='rbf',
                gamma='scale',
                probability=True,
                class_weight='balanced',
                cache_size=1000,
                verbose=False
            )
        
        elif self.model_type == 'rf':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                max_features='sqrt',
                class_weight='balanced',
                n_jobs=-1,
                random_state=42,
                verbose=0
            )
        
        elif self.model_type == 'knn':
            self.model = KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                algorithm='auto',
                leaf_size=30,
                n_jobs=-1
            )
        
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict:
        X_scaled = self.scaler.fit_transform(X)
        
        self.model.fit(X_scaled, y)
        history = {}
        
        if X_val is not None:
            y_val_pred = self.predict_proba(X_val)
            val_f1 = f1_score(y_val, (y_val_pred > 0.5).astype(int))
            val_auc = roc_auc_score(y_val, y_val_pred)
            history = {'val_f1': val_f1, 'val_auc': val_auc}
        
        self.is_fitted = True
        
        return history
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("模型未训练")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs > threshold).astype(int)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray, 
                threshold: float = 0.5) -> Dict[str, float]:
        y_pred_proba = self.predict_proba(X)
        y_pred = (y_pred_proba > threshold).astype(int)
        
        metrics = {
            'f1': f1_score(y, y_pred),
            'auc': roc_auc_score(y, y_pred_proba),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'accuracy': np.mean(y == y_pred)
        }
        
        return metrics
    
    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'model_type': self.model_type,
                'is_fitted': self.is_fitted
            }, f)
    
    def load(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.scaler = data['scaler']
        self.model_type = data['model_type']
        self.is_fitted = data['is_fitted']
    
    def get_feature_importance(self, feature_names: list = None) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("模型未训练")
        
        if self.model_type == 'ensemble':
            importances = []
            for name, model in self.model.items():
                if hasattr(model, 'feature_importances_'):
                    importances.append(model.feature_importances_)
            
            if importances:
                avg_importance = np.mean(importances, axis=0)
            else:
                return {}
        elif hasattr(self.model, 'feature_importances_'):
            avg_importance = self.model.feature_importances_
        else:
            return {}
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(avg_importance))]
        
        importance_dict = dict(zip(feature_names, avg_importance))
        sorted_importance = dict(sorted(importance_dict.items(), 
                                       key=lambda x: x[1], reverse=True))
        
        return sorted_importance


if __name__ == '__main__':
    X_train = np.random.randn(1000, 50)
    y_train = np.random.randint(0, 2, 1000)
    X_test = np.random.randn(200, 50)
    y_test = np.random.randint(0, 2, 200)
    
    clf = ForgeryClassifier(model_type='xgboost')
    clf.fit(X_train, y_train, X_test, y_test)
    
    metrics = clf.evaluate(X_test, y_test)
    
    clf.save('test_model.pkl')
    clf_loaded = ForgeryClassifier()
    clf_loaded.load('test_model.pkl')
