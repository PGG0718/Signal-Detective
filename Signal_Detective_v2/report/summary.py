def build_summary(signal,analysis):
    rec=analysis["recommendation"]
    return {"experiment_type":signal.experiment_type,"sample_count":signal.sample_count,"signal_unit":signal.signal_unit,"time_unit":signal.time_unit,"metadata":dict(signal.metadata),"noise_analysis":analysis["noise"],"recommended_filter":rec["recommended"],"recommendation_reason":rec["recommendation_reason"],"excluded":[r for r in rec["all_candidates"] if "excluded_reason" in r],"ranking":[{"filter":r["filter"],"score":r["score"],"metrics":r["metrics"]} for r in rec["ranking"]],"caveat":rec["caveat"]}
