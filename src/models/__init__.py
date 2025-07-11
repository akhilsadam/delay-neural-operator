import os

# add top-level files as possible modules except interface.py and __init__.py

__all__ = [f[:-3] for f in os.listdir(os.path.dirname(__file__)) if f.endswith('.py') and f not in ['__init__.py', 'interface.py']]
models = {
    name: __import__(f'models.{name}', fromlist=['']) for name in __all__
}