<img width="1470" height="683" alt="Screenshot 2026-05-02 at 11 44 16" src="https://github.com/user-attachments/assets/219be361-3756-47db-8d67-9d216ef7ebaf" />

#  Beneficiary Impact Prediction Model

##  Overview

The Beneficiary Impact Prediction Model is a machine learning-inspired NGO decision support system designed to predict beneficiary impact levels and identify potential dropout risks.

This project helps NGOs monitor program effectiveness, identify beneficiaries who may need extra support, and improve long-term outcomes.

---

## ❗ Problem

NGOs often support beneficiaries through training, education, health, empowerment, or livelihood programs.

However, many organizations struggle to answer:

- Which beneficiaries are likely to benefit the most?
- Who may drop out before completing the program?
- What barriers are affecting participation?
- How can support be personalized?

Without data, these decisions are often manual and reactive.

---

##  Solution

This system uses beneficiary data to:

- Predict impact level
- Estimate dropout risk
- Suggest recommended actions
- Highlight key barriers
- Support better monitoring and evaluation

---

##  Features

- 📁 Upload beneficiary dataset
- 🧠 Predict beneficiary impact level
- ⚠️ Identify dropout risk
- 📊 Dashboard charts and summaries
- 🧾 Individual beneficiary result cards
- 📥 Download prediction results as CSV
- 📄 Generate beneficiary reports
- 💡 Recommended action suggestions

---

##  Tech Stack

- Python
- Pandas
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

---

## Live Demo: 
https://ngo-beneficiary-impact-prediction-system-ebfxpqcuygtkjmctxfhqx.streamlit.app/

---

## Model Logic

The model uses beneficiary-related indicators such as:

Attendance rate
Program type
Skill improvement
Financial difficulty
Access to resources
Support received
Engagement level

The system classifies beneficiaries into categories such as:

High Impact Potential
Moderate Impact Potential
Low Impact Potential
High Dropout Risk

---

## Dashboard Insights

The dashboard can help NGOs understand:

Impact distribution
Dropout risk by gender or program type
Average attendance by program
Skill improvement patterns
Barriers affecting participation

---

## Real-World Relevance

This project supports NGO monitoring and evaluation by helping organizations:

Identify beneficiaries needing extra support
Improve program completion rates
Strengthen impact reporting
Make data-driven intervention decisions
Support donor transparency and accountability

---

## Social Impact Use Case

An NGO running a women empowerment or youth skills program can use this model to identify participants who may need mentoring, financial support, follow-up calls, or additional learning resources.

This makes support more proactive instead of waiting until beneficiaries drop out.

---

## Future Improvements

Add real NGO dataset integration
Improve model training with larger datasets
Add SMS/email follow-up alerts
Add role-based admin dashboard
Deploy full-stack version with database
Add explainable AI feature importance

---

## Ethical Disclaimer

This system is a decision-support tool and should not replace human judgment. Predictions should be used alongside field observations, beneficiary feedback, and professional NGO decision-making.

The model is designed to support early intervention, not to exclude beneficiaries from programs.

---

## 👩🏽‍💻 Author

Rofiyat Aliyu
AI & Data for Social Impact

---

##  How to Run

```bash
pip install -r requirements.txt
streamlit run app.py

