# models/base_detector.py
from abc import ABC, abstractmethod

class BaseDetector(ABC):
    @abstractmethod
    def train(self, *args, **kwargs):
        pass

    @abstractmethod
    def predict(self, text, **kwargs):
        """Return dict with keys like: {'label':bool,'score':float,'meta':{}}"""
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    @abstractmethod
    def load(self, path: str):
        pass
