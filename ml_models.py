"""
Machine learning models and training pipeline
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.feature_selection import SelectFromModel
import warnings
warnings.filterwarnings('ignore')

# Optional advanced libraries
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

class MLModelManager:
    """Manages ML model training and prediction pipeline"""
    
    def __init__(self, config):
        self.config = config
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.model_scores = {}
    
    def get_model_candidates(self) -> Dict[str, Any]:
        """Get EXPANDED model configurations for better performance"""
        models = {
            'rf_aggressive': RandomForestClassifier(
                n_estimators=200,  # More trees
                max_depth=12,      # Deeper trees for complex patterns
                min_samples_split=10,  # More granular
                min_samples_leaf=5,
                max_features=0.8,  # Use more features
                random_state=42,
                n_jobs=-1,
                class_weight='balanced_subsample'
            ),
            'rf_conservative': RandomForestClassifier(
                n_estimators=150,
                max_depth=8,
                min_samples_split=20,
                min_samples_leaf=10,
                max_features='sqrt',
                random_state=43,
                n_jobs=-1,
                class_weight='balanced'
            ),
            'gb_deep': GradientBoostingClassifier(
                n_estimators=300,  # Many more estimators
                max_depth=8,       # Deeper
                learning_rate=0.05, # Lower learning rate
                subsample=0.8,
                max_features=0.8,
                random_state=42
            ),
            'gb_fast': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.9,
                random_state=43
            ),
            'mlp_large': MLPClassifier(
                hidden_layer_sizes=(200, 100, 50),  # Much larger network
                alpha=0.001,  # Less regularization
                max_iter=1000,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.2,
                learning_rate_init=0.001
            ),
            'mlp_wide': MLPClassifier(
                hidden_layer_sizes=(150, 150),  # Wide network
                alpha=0.01,
                max_iter=800,
                random_state=43,
                early_stopping=True,
                validation_fraction=0.15
            )
        }
        
        # Add XGBoost variants if available
        if HAS_XGBOOST:
            models.update({
                'xgb_aggressive': XGBClassifier(
                    n_estimators=300,
                    max_depth=8,      # Deeper
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    gamma=0,          # No regularization
                    random_state=42,
                    eval_metric='logloss',
                    use_label_encoder=False,
                    tree_method='hist'
                ),
                'xgb_balanced': XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.08,
                    subsample=0.85,
                    colsample_bytree=0.9,
                    gamma=0.1,
                    random_state=43,
                    eval_metric='logloss',
                    use_label_encoder=False
                )
            })
        
        # Add LightGBM variants if available  
        if HAS_LIGHTGBM:
            models.update({
                'lgbm_aggressive': LGBMClassifier(
                    n_estimators=300,
                    num_leaves=63,    # More leaves
                    learning_rate=0.05,
                    feature_fraction=0.8,
                    bagging_fraction=0.8,
                    bagging_freq=5,
                    random_state=42,
                    verbosity=-1,
                    force_col_wise=True
                ),
                'lgbm_fast': LGBMClassifier(
                    n_estimators=150,
                    num_leaves=31,
                    learning_rate=0.1,
                    feature_fraction=0.9,
                    bagging_fraction=0.9,
                    random_state=43,
                    verbosity=-1
                )
            })
        
        # Add CatBoost if available
        if HAS_CATBOOST:
            models.update({
                'catboost': CatBoostClassifier(
                    iterations=200,
                    depth=8,
                    learning_rate=0.08,
                    random_seed=42,
                    verbose=False,
                    allow_writing_files=False
                )
            })
        
        return models
    
    def train_model(self, symbol: str, features: pd.DataFrame, 
                   targets: pd.DataFrame) -> bool:
        """Train best model for a specific symbol"""
        
        # Prepare data
        target_col = 'direction'
        valid_idx = targets[target_col].notna() & features.notna().all(axis=1)
        
        X = features[valid_idx].iloc[:-5]  # Remove last 5 rows (no targets)
        y = targets[valid_idx][target_col].iloc[:-5]
        
        # Check data quality - REDUCED requirements for more trading
        if len(X) < self.config.min_history_days:
            return False
        
        if y.sum() < 15:  # REDUCED minimum positive cases
            return False
        
        # Feature selection (top 70% of features - more lenient)
        selector = SelectFromModel(
            RandomForestClassifier(n_estimators=50, random_state=42),
            threshold='0.7*median'  # Even more lenient
        )
        
        try:
            X_selected = selector.fit_transform(X, y)
        except:
            print(f"  {symbol}: Feature selection failed")
            return False
        
        if X_selected.shape[1] < 5:
            print(f"  {symbol}: Too few features selected ({X_selected.shape[1]})")
            return False
        
        # Scale features
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_selected)
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=self.config.cv_folds, test_size=60)
        models = self.get_model_candidates()
        
        best_model = None
        best_score = 0
        best_name = ""
        
        # Train and validate each model - USE ENSEMBLE APPROACH
        model_results = []
        
        for name, model in models.items():
            scores = []
            
            for train_idx, val_idx in tscv.split(X_scaled):
                try:
                    X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    model.fit(X_train, y_train)
                    
                    if hasattr(model, 'predict_proba'):
                        y_proba = model.predict_proba(X_val)[:, 1]
                        y_pred = (y_proba > 0.5).astype(int)
                    else:
                        y_pred = model.predict(X_val)
                    
                    # More aggressive scoring - favor recall
                    accuracy = accuracy_score(y_val, y_pred)
                    precision = precision_score(y_val, y_pred, zero_division=0)
                    recall = recall_score(y_val, y_pred, zero_division=0)
                    
                    # Score emphasizes catching positive moves
                    score = 0.4 * accuracy + 0.3 * precision + 0.3 * recall
                    scores.append(score)
                    
                except Exception as e:
                    continue
            
            if len(scores) >= 2:
                avg_score = np.mean(scores)
                score_std = np.std(scores)
                
                if avg_score > self.config.min_accuracy_threshold:
                    model_results.append((name, model, avg_score, score_std))
        
        # Sort by score and take top models
        model_results.sort(key=lambda x: x[2], reverse=True)
        
        if len(model_results) > 0:
            # Train ensemble of top models or single best model
            if len(model_results) >= self.config.ensemble_size:
                # Use ensemble of top models
                ensemble_models = []
                ensemble_weights = []
                
                for i in range(self.config.ensemble_size):
                    name, model, score, std = model_results[i]
                    model.fit(X_scaled, y)
                    ensemble_models.append(model)
                    ensemble_weights.append(score)
                
                # Normalize weights
                total_weight = sum(ensemble_weights)
                ensemble_weights = [w/total_weight for w in ensemble_weights]
                
                self.models[symbol] = {
                    'type': 'ensemble',
                    'models': ensemble_models,
                    'weights': ensemble_weights
                }
                print(f"  {symbol}: Ensemble of {len(ensemble_models)} models")
            else:
                # Use single best model
                best_name, best_model, best_score, _ = model_results[0]
                best_model.fit(X_scaled, y)
                self.models[symbol] = best_model
                print(f"  {symbol}: {best_name} - Score: {best_score:.3f}")
            
            self.scalers[symbol] = scaler
            self.feature_selectors[symbol] = selector
            self.model_scores[symbol] = model_results[0][2]
            return True
        else:
            return False
    
    def predict(self, symbol: str, features: pd.DataFrame) -> Tuple[int, float]:
        """Enhanced prediction with ensemble support"""
        if symbol not in self.models:
            return 0, 0.5
        
        try:
            # Get latest features
            latest_features = features.iloc[-1:].values.reshape(1, -1)
            
            # Transform features
            X_selected = self.feature_selectors[symbol].transform(latest_features)
            X_scaled = self.scalers[symbol].transform(X_selected)
            
            # Get prediction
            model = self.models[symbol]
            
            if isinstance(model, dict) and model.get('type') == 'ensemble':
                # Ensemble prediction
                predictions = []
                confidences = []
                
                for i, ensemble_model in enumerate(model['models']):
                    if hasattr(ensemble_model, 'predict_proba'):
                        proba = ensemble_model.predict_proba(X_scaled)[0]
                        conf = proba[1] if len(proba) > 1 else 0.5
                        pred = 1 if conf > 0.5 else 0
                    else:
                        pred = ensemble_model.predict(X_scaled)[0]
                        conf = 0.6
                    
                    predictions.append(pred)
                    confidences.append(conf)
                
                # Weighted ensemble
                weights = model['weights']
                final_confidence = sum(c * w for c, w in zip(confidences, weights))
                final_prediction = 1 if final_confidence > 0.5 else 0
                
                return final_prediction, final_confidence
            else:
                # Single model prediction
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(X_scaled)[0]
                    confidence = probabilities[1] if len(probabilities) > 1 else 0.5
                    prediction = 1 if confidence > 0.5 else 0
                else:
                    prediction = model.predict(X_scaled)[0]
                    confidence = 0.6
                
                return prediction, confidence
            
        except Exception as e:
            return 0, 0.5
    
    def get_model_info(self) -> Dict[str, Dict]:
        """Get information about trained models"""
        info = {}
        for symbol in self.models:
            model = self.models[symbol]
            info[symbol] = {
                'type': type(model).__name__,
                'score': self.model_scores.get(symbol, 0),
                'features': self.feature_selectors[symbol].get_support().sum()
            }
        return info