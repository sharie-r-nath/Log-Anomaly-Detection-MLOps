def soc_analyst_agent(prediction, anomaly_score=None, model_name="Best_BGL_Anomaly_Model"):

    if anomaly_score is None:
        anomaly_score = float(prediction)

    if prediction == 1 or anomaly_score >= 0.8:
        risk_level = "Critical"
        recommendation = "Immediate investigation required"
        reason = "The model classified this log event as anomalous."
        next_action = "Escalate to SOC/NOC analyst."

    elif anomaly_score >= 0.6:
        risk_level = "High"
        recommendation = "Investigate soon"
        reason = "The anomaly score is high."
        next_action = "Review related logs."

    elif anomaly_score >= 0.4:
        risk_level = "Medium"
        recommendation = "Monitor closely"
        reason = "The event shows moderate deviation."
        next_action = "Continue observation."

    else:
        risk_level = "Low"
        recommendation = "No immediate action"
        reason = "The event appears normal."
        next_action = "Continue monitoring."

    return {
        "agent": "AI SOC Analyst Agent",
        "model_used": model_name,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "reason": reason,
        "next_action": next_action
    }