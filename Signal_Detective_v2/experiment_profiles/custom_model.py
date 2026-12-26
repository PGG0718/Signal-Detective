"""Safe, restricted mathematical expression models (no eval/exec)."""
from __future__ import annotations
import ast, json, math
from pathlib import Path
import numpy as np

_FUNCTIONS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
              "sqrt": np.sqrt, "log": np.log, "log10": np.log10,
              "abs": np.abs, "tanh": np.tanh}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_BINOPS = {ast.Add: lambda a,b:a+b, ast.Sub:lambda a,b:a-b,
           ast.Mult:lambda a,b:a*b, ast.Div:lambda a,b:a/b,
           ast.Pow:lambda a,b:a**b, ast.Mod:lambda a,b:a%b}
_UNARY = {ast.UAdd:lambda a:+a, ast.USub:lambda a:-a}

class SafeExpression:
    def __init__(self, expression: str, independent_variable: str = "t", parameters=()):
        self.expression=expression; self.independent_variable=independent_variable
        self.parameters=tuple(parameters)
        if not independent_variable.isidentifier() or any(not p.isidentifier() for p in self.parameters):
            raise ValueError("Variable and parameter names must be valid identifiers.")
        if len(set(self.parameters)) != len(self.parameters) or independent_variable in self.parameters:
            raise ValueError("Parameter names must be unique and differ from the independent variable.")
        try: self.tree=ast.parse(expression,mode="eval").body
        except SyntaxError as exc: raise ValueError("Invalid mathematical expression.") from exc
        self._validate(self.tree)
    def _validate(self,node):
        if isinstance(node,ast.Constant):
            if not isinstance(node.value,(int,float)): raise ValueError("Only numeric constants are allowed.")
        elif isinstance(node,ast.Name):
            if node.id not in set(self.parameters)|{self.independent_variable}|set(_FUNCTIONS)|set(_CONSTANTS): raise ValueError(f"Unknown symbol: {node.id}")
        elif isinstance(node,ast.BinOp) and type(node.op) in _BINOPS:
            self._validate(node.left); self._validate(node.right)
        elif isinstance(node,ast.UnaryOp) and type(node.op) in _UNARY: self._validate(node.operand)
        elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
            for arg in node.args:self._validate(arg)
        else: raise ValueError("Expression contains an unsupported operation.")
    def _eval(self,node,env):
        if isinstance(node,ast.Constant): return node.value
        if isinstance(node,ast.Name):
            if node.id in env:return env[node.id]
            if node.id in _CONSTANTS:return _CONSTANTS[node.id]
            raise ValueError(f"Missing parameter: {node.id}")
        if isinstance(node,ast.BinOp): return _BINOPS[type(node.op)](self._eval(node.left,env),self._eval(node.right,env))
        if isinstance(node,ast.UnaryOp): return _UNARY[type(node.op)](self._eval(node.operand,env))
        if isinstance(node,ast.Call): return _FUNCTIONS[node.func.id](*[self._eval(a,env) for a in node.args])
        raise ValueError("Unsupported expression.")
    def evaluate(self,x,**parameters):
        missing=set(self.parameters)-set(parameters)
        extra=set(parameters)-set(self.parameters)
        if missing: raise ValueError(f"Missing required parameters: {sorted(missing)}")
        if extra: raise ValueError(f"Unexpected parameters: {sorted(extra)}")
        env={self.independent_variable:np.asarray(x,dtype=float),**parameters}
        with np.errstate(all="ignore"): result=np.asarray(self._eval(self.tree,env),dtype=float)
        if result.ndim==0: result=np.full(np.asarray(x).shape,float(result))
        if result.shape!=np.asarray(x).shape: raise ValueError("Model output shape must match the independent variable.")
        if not np.all(np.isfinite(result)): raise ValueError("Model produced NaN or infinite values; check its domain and parameters.")
        return result

class CustomModelRegistry:
    def __init__(self,path="custom_models.json"):
        self.path=Path(path); self.models={}; self.load()
    def register(self,name,expression,independent_variable="t",parameters=(),units=None,applicability=""):
        if not name.strip(): raise ValueError("Model name cannot be empty.")
        if name in self.models: raise ValueError("A model with this name already exists.")
        SafeExpression(expression,independent_variable,parameters)
        self.models[name]={"name":name,"expression":expression,"independent_variable":independent_variable,"parameters":list(parameters),"units":units or {},"applicability":applicability}
        self.save()
    def evaluate(self,name,x,**parameters):
        item=self.models[name]; return SafeExpression(item["expression"],item["independent_variable"],item["parameters"]).evaluate(x,**parameters)
    def delete(self,name):
        if name not in self.models: raise KeyError(name)
        del self.models[name]; self.save()
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True); self.path.write_text(json.dumps(self.models,ensure_ascii=False,indent=2),encoding="utf-8")
    def load(self):
        if self.path.exists():
            loaded=json.loads(self.path.read_text(encoding="utf-8"))
            for item in loaded.values(): SafeExpression(item["expression"],item["independent_variable"],item["parameters"])
            self.models=loaded
