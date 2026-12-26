from experiment_profiles.base_profile import BaseExperimentProfile
class CustomProfile(BaseExperimentProfile):
    name="custom"
    def reference(self,time,parameters):
        model=parameters.get("model")
        if model is None: raise ValueError("A custom model callable is required.")
        return model(time,**parameters.get("parameters",{}))
    def metrics(self,time,values):
        import numpy as np
        y=np.asarray(values,float); return {"sample_count":len(y),"minimum":float(np.min(y)),"maximum":float(np.max(y)),"range":float(np.ptp(y))}
