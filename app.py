from flask import Flask, render_template, request, send_file, session
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go
import mysql.connector
import joblib
import os
import requests
from dotenv import load_dotenv

# ===================================
# REPORTLAB
# ===================================

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet

# ===================================
# FLASK APP
# ===================================

app = Flask(__name__)
load_dotenv()

app.secret_key = os.getenv("FLASK_SECRET_KEY")
# ===================================
# OPENROUTER API
# ===================================

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
# ===================================
# MYSQL CONNECTION
# ===================================

db = mysql.connector.connect(
    host=os.getenv("MYSQL_HOST"),
    user=os.getenv("MYSQL_USER"),
    password=os.getenv("MYSQL_PASSWORD"),
    database=os.getenv("MYSQL_DATABASE")
)

cursor = db.cursor()

# ===================================
# LOAD ML MODEL
# ===================================

model = joblib.load("models/heart_disease_model.pkl")

# ===================================
# DASHBOARD PAGE
# ===================================

@app.route('/')
def dashboard():

    # TOTAL COUNTS

    cursor.execute("SELECT COUNT(*) FROM user_assessments")
    total_assessments = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*)
        FROM user_assessments
        WHERE lifestyle_risk='High Risk'
    """)
    high_risk_count = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*)
        FROM user_assessments
        WHERE lifestyle_risk='Moderate Risk'
    """)
    moderate_risk_count = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*)
        FROM user_assessments
        WHERE lifestyle_risk='Low Risk'
    """)
    low_risk_count = cursor.fetchone()[0]

    # RISK DISTRIBUTION

    risk_query = """
    SELECT lifestyle_risk, COUNT(*) as count
    FROM user_assessments
    GROUP BY lifestyle_risk
    """

    risk_df = pd.read_sql(risk_query, db)

    risk_chart = px.pie(
        risk_df,
        names='lifestyle_risk',
        values='count',
        title='Risk Distribution'
    )

    risk_graph = pio.to_html(
        risk_chart,
        full_html=False
    )

    # SMOKING ANALYSIS

    smoking_query = """
    SELECT smoking, COUNT(*) as count
    FROM user_assessments
    GROUP BY smoking
    """

    smoking_df = pd.read_sql(smoking_query, db)

    smoking_chart = px.bar(
        smoking_df,
        x='smoking',
        y='count',
        color='smoking',
        title='Smoking Habit Analysis'
    )

    smoking_graph = pio.to_html(
        smoking_chart,
        full_html=False
    )

    # EXERCISE ANALYSIS

    exercise_query = """
    SELECT exercise, COUNT(*) as count
    FROM user_assessments
    GROUP BY exercise
    """

    exercise_df = pd.read_sql(exercise_query, db)

    exercise_chart = px.bar(
        exercise_df,
        x='exercise',
        y='count',
        color='exercise',
        title='Exercise Frequency Analysis'
    )

    exercise_graph = pio.to_html(
        exercise_chart,
        full_html=False
    )

    # BMI ANALYSIS

    bmi_categories = {
        "Underweight": 2,
        "Normal": 8,
        "Overweight": 10,
        "Obese": 5
    }

    bmi_df = pd.DataFrame({
        'BMI Category': list(bmi_categories.keys()),
        'Count': list(bmi_categories.values())
    })

    bmi_chart = px.bar(
        bmi_df,
        x='BMI Category',
        y='Count',
        color='BMI Category',
        title='BMI Category Analysis'
    )

    bmi_graph = pio.to_html(
        bmi_chart,
        full_html=False
    )

    # HIGH RISK USERS

    cursor.execute("""
        SELECT
            age,
            gender,
            smoking,
            exercise,
            lifestyle_risk
        FROM user_assessments
        WHERE lifestyle_risk='High Risk'
        ORDER BY id DESC
        LIMIT 5
    """)

    high_risk_users = cursor.fetchall()

    return render_template(

        'dashboard.html',

        total_assessments=total_assessments,

        high_risk_count=high_risk_count,

        moderate_risk_count=moderate_risk_count,

        low_risk_count=low_risk_count,

        risk_graph=risk_graph,

        smoking_graph=smoking_graph,

        exercise_graph=exercise_graph,

        bmi_graph=bmi_graph,

        high_risk_users=high_risk_users
    )

# ===================================
# ASSESSMENT PAGE
# ===================================

@app.route('/assessment')
def assessment():

    return render_template('assessment.html')

# ===================================
# ADVANCED PREDICTION ROUTE
# ===================================

@app.route('/predict', methods=['POST'])
def predict():

    age = int(request.form['age'])

    gender = request.form['gender']

    height = float(request.form['height'])

    weight = float(request.form['weight'])

    smoking = request.form['smoking']

    alcohol = request.form['alcohol']

    exercise = request.form['exercise']

    sleep = request.form['sleep']

    stress = request.form['stress']

    diet = request.form['diet']

    chest_pain = request.form['chest_pain']

    fatigue = request.form['fatigue']

    breath_shortness = request.form['breath_shortness']

    dizziness = request.form['dizziness']

    headache = request.form['headache']

    weakness = request.form['weakness']

    bp = request.form['bp']

    cholesterol_input = request.form['cholesterol']

    diabetes = request.form['diabetes']

    family_history = request.form['family_history']

    # BMI

    height_m = height / 100

    bmi = round(weight / (height_m ** 2), 2)

    # RISK ENGINE

    risk_score = 0

    if age > 50:
        risk_score += 2

    elif age > 35:
        risk_score += 1

    if bmi >= 30:
        risk_score += 3

    elif bmi >= 25:
        risk_score += 2

    if smoking == "yes":
        risk_score += 3

    if alcohol == "frequent":
        risk_score += 2

    elif alcohol == "sometimes":
        risk_score += 1

    if exercise == "none":
        risk_score += 3

    elif exercise == "sometimes":
        risk_score += 1

    if sleep == "poor":
        risk_score += 2

    elif sleep == "average":
        risk_score += 1

    if stress == "high":
        risk_score += 3

    elif stress == "moderate":
        risk_score += 1

    if diet == "poor":
        risk_score += 2

    elif diet == "average":
        risk_score += 1

    if chest_pain == "severe":
        risk_score += 4

    elif chest_pain == "moderate":
        risk_score += 3

    elif chest_pain == "mild":
        risk_score += 1

    if fatigue == "yes":
        risk_score += 2

    if breath_shortness == "yes":
        risk_score += 3

    if dizziness == "yes":
        risk_score += 2

    if headache == "yes":
        risk_score += 1

    if weakness == "yes":
        risk_score += 2

    if bp == "yes":
        risk_score += 3

    if cholesterol_input == "yes":
        risk_score += 3

    if diabetes == "yes":
        risk_score += 3

    if family_history == "yes":
        risk_score += 2

    # HEALTH SCORE

    health_score = max(100 - (risk_score * 4), 10)

    # RISK CATEGORY

    if risk_score >= 22:

        lifestyle_risk = "High Risk"
        risk_color = "red"

    elif risk_score >= 12:

        lifestyle_risk = "Moderate Risk"
        risk_color = "orange"

    else:

        lifestyle_risk = "Low Risk"
        risk_color = "green"

    # ML PREDICTION

    sex = 1 if gender == "male" else 0

    if chest_pain == "severe":
        cp = 0

    elif chest_pain == "moderate":
        cp = 1

    elif chest_pain == "mild":
        cp = 2

    else:
        cp = 3

    trestbps = 150 if bp == "yes" else 120

    chol = 260 if cholesterol_input == "yes" else 180

    exang = 1 if breath_shortness == "yes" else 0

    if exercise == "regular":
        thalach = 170

    elif exercise == "sometimes":
        thalach = 150

    else:
        thalach = 120

    oldpeak = 3 if fatigue == "yes" else 1

    ca = 2 if smoking == "yes" else 0

    thal = 2 if diabetes == "yes" else 1

    features = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        0,
        0,
        thalach,
        exang,
        oldpeak,
        0,
        ca,
        thal
    ]])

    prediction = model.predict(features)

    if prediction[0] == 1:

        ml_prediction = "Potential Heart Disease Risk Detected"

    else:

        ml_prediction = "No Major Heart Disease Risk Detected"

    # DETECTED FACTORS

    detected_factors = []

    if bmi >= 25:
        detected_factors.append("High BMI")

    if smoking == "yes":
        detected_factors.append("Smoking Habit")

    if alcohol == "frequent":
        detected_factors.append("Frequent Alcohol Consumption")

    if stress == "high":
        detected_factors.append("High Stress Level")

    if sleep == "poor":
        detected_factors.append("Poor Sleep Quality")

    if exercise == "none":
        detected_factors.append("Low Physical Activity")

    if bp == "yes":
        detected_factors.append("High Blood Pressure")

    if cholesterol_input == "yes":
        detected_factors.append("High Cholesterol")

    if diabetes == "yes":
        detected_factors.append("Diabetes")

    if family_history == "yes":
        detected_factors.append("Family Heart Disease History")

    # RECOMMENDATIONS

    recommendations = []

    if bmi >= 25:

        recommendations.append(
            "Maintain healthy body weight through balanced diet and exercise."
        )

    if smoking == "yes":

        recommendations.append(
            "Reduce or stop smoking to improve cardiovascular health."
        )

    if stress == "high":

        recommendations.append(
            "Practice stress management techniques such as meditation and relaxation."
        )

    if sleep == "poor":

        recommendations.append(
            "Improve sleep quality by maintaining consistent sleep schedule."
        )

    if exercise == "none":

        recommendations.append(
            "Engage in regular physical activity at least 30 minutes daily."
        )

    if bp == "yes":

        recommendations.append(
            "Monitor blood pressure regularly and reduce salt intake."
        )

    if cholesterol_input == "yes":

        recommendations.append(
            "Avoid oily and processed foods to manage cholesterol."
        )

    if diabetes == "yes":

        recommendations.append(
            "Maintain blood sugar control through proper diet and monitoring."
        )

    if not recommendations:

        recommendations.append(
            "Maintain your healthy lifestyle and continue regular health checkups."
        )

    recommendation = " ".join(recommendations)

    # INSIGHT ANALYSIS

    if bmi < 18.5:

        bmi_status = "Underweight"

    elif bmi < 25:

        bmi_status = "Normal"

    elif bmi < 30:

        bmi_status = "Overweight"

    else:

        bmi_status = "Obese"

    if stress == "high":

        stress_status = "High Stress"

    elif stress == "moderate":

        stress_status = "Moderate Stress"

    else:

        stress_status = "Low Stress"

    if sleep == "poor":

        sleep_status = "Poor Sleep"

    elif sleep == "average":

        sleep_status = "Average Sleep"

    else:

        sleep_status = "Healthy Sleep"

    lifestyle_score = max(100 - (risk_score * 3), 20)

    if exercise == "regular":

        fitness_level = "Good"

    elif exercise == "sometimes":

        fitness_level = "Average"

    else:

        fitness_level = "Poor"

    health_insights = []

    if bmi >= 25:

        health_insights.append(
            "Your BMI indicates increased health risk due to excess body weight."
        )

    if stress == "high":

        health_insights.append(
            "High stress levels may negatively affect cardiovascular health."
        )

    if sleep == "poor":

        health_insights.append(
            "Poor sleep quality may reduce overall wellness and immunity."
        )

    if smoking == "yes":

        health_insights.append(
            "Smoking significantly increases cardiovascular disease risk."
        )

    if not health_insights:

        health_insights.append(
            "Your overall lifestyle indicators appear relatively healthy."
        )

    # GAUGE CHART

    gauge_chart = go.Figure(go.Indicator(

        mode="gauge+number",

        value=health_score,

        title={'text': "Overall Health Score"},

        gauge={

            'axis': {'range': [0, 100]},

            'bar': {'color': risk_color},

            'steps': [

                {'range': [0, 40], 'color': '#ffcccc'},

                {'range': [40, 70], 'color': '#fff3cd'},

                {'range': [70, 100], 'color': '#d4edda'}

            ]
        }
    ))

    gauge_chart.update_layout(height=400)

    gauge_graph = pio.to_html(
        gauge_chart,
        full_html=False
    )

    # SAVE TO MYSQL

    insert_query = """
    INSERT INTO user_assessments (
        age,
        gender,
        smoking,
        exercise,
        chest_pain,
        breath_shortness,
        fatigue,
        bp,
        cholesterol,
        diabetes,
        lifestyle_risk,
        ml_prediction,
        recommendation
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    values = (
        age,
        gender,
        smoking,
        exercise,
        chest_pain,
        breath_shortness,
        fatigue,
        bp,
        cholesterol_input,
        diabetes,
        lifestyle_risk,
        ml_prediction,
        recommendation
    )

    cursor.execute(insert_query, values)

    db.commit()

    return render_template(

        'assessment.html',

        prediction_text=f"{lifestyle_risk} | {ml_prediction}",

        recommendation=recommendation,

        health_score=health_score,

        risk_color=risk_color,

        bmi=bmi,

        detected_factors=detected_factors,

        gauge_graph=gauge_graph,

        bmi_status=bmi_status,

        stress_status=stress_status,

        sleep_status=sleep_status,

        lifestyle_score=lifestyle_score,

        fitness_level=fitness_level,

        health_insights=health_insights
    )

# ===================================
# HISTORY PAGE
# ===================================

@app.route('/history')
def history():

    cursor.execute("""
        SELECT
            id,
            age,
            gender,
            smoking,
            exercise,
            lifestyle_risk,
            ml_prediction,
            created_at
        FROM user_assessments
        ORDER BY id DESC
    """)

    recent_assessments = cursor.fetchall()

    return render_template(
        'history.html',
        recent_assessments=recent_assessments
    )

# ===================================
# ABOUT PAGE
# ===================================

@app.route('/about')
def about():

    return render_template('about.html')

# ===================================
# AI CHATBOT PAGE
# ===================================

@app.route('/chatbot', methods=['GET', 'POST'])
def chatbot():

    bot_response = ""

    user_message = ""

    # ===================================
    # INITIALIZE MEMORY
    # ===================================

    if 'chat_history' not in session:

        session['chat_history'] = []

    # ===================================
    # HANDLE POST REQUEST
    # ===================================

    if request.method == 'POST':

        user_message = request.form['user_input']

        # SAVE USER MESSAGE

        session['chat_history'].append({

            "role": "user",

            "content": user_message
        })

        session.modified = True

        try:

            response = requests.post(

                url="https://openrouter.ai/api/v1/chat/completions",

                headers={

                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",

                    "Content-Type": "application/json"
                },

                json={

                    "model": "openai/gpt-3.5-turbo",

                    "messages": [

                        {

                            "role": "system",

                            "content": """
                            You are an AI Healthcare Assistant.

                            Remember previous conversation context.

                            If user mentions new symptoms,
                            combine them with earlier symptoms.

                            Provide:
                            - symptom awareness
                            - preventive healthcare guidance
                            - wellness suggestions
                            - doctor consultation warnings

                            Never provide dangerous prescriptions.
                            """
                        }

                    ] + session['chat_history']

                }

            )

            data = response.json()

            print(data)

            if 'choices' in data:

                bot_response = data['choices'][0]['message']['content']

                # SAVE ASSISTANT RESPONSE

                session['chat_history'].append({

                    "role": "assistant",

                    "content": bot_response[:500]
                })

                # LIMIT MEMORY

                if len(session['chat_history']) > 6:

                    session['chat_history'] = session['chat_history'][-6:]

                session.modified = True

            else:

                bot_response = f"API Error: {data}"

        except Exception as e:

            print(e)

            bot_response = f"System Error: {str(e)}"

    # ===================================
    # RENDER PAGE
    # ===================================

    return render_template(

        'chatbot.html',

        bot_response=bot_response,

        user_message=user_message
    )

# ===================================
# PDF REPORT
# ===================================

@app.route('/download_report')
def download_report():

    cursor.execute("""
        SELECT
            age,
            gender,
            smoking,
            exercise,
            lifestyle_risk,
            ml_prediction,
            recommendation,
            created_at
        FROM user_assessments
        ORDER BY id DESC
        LIMIT 1
    """)

    report_data = cursor.fetchone()

    if not os.path.exists("reports"):

        os.makedirs("reports")

    file_path = "reports/health_report.pdf"

    doc = SimpleDocTemplate(file_path)

    styles = getSampleStyleSheet()

    elements = []

    title = Paragraph(
        "Healthcare Risk Assessment Report",
        styles['Title']
    )

    elements.append(title)

    elements.append(Spacer(1, 20))

    content = f"""
    <b>Age:</b> {report_data[0]}<br/><br/>
    <b>Gender:</b> {report_data[1]}<br/><br/>
    <b>Smoking:</b> {report_data[2]}<br/><br/>
    <b>Exercise:</b> {report_data[3]}<br/><br/>
    <b>Risk Level:</b> {report_data[4]}<br/><br/>
    <b>ML Prediction:</b> {report_data[5]}<br/><br/>
    <b>Recommendations:</b><br/>
    {report_data[6]}<br/><br/>
    <b>Generated On:</b> {report_data[7]}
    """

    paragraph = Paragraph(
        content,
        styles['BodyText']
    )

    elements.append(paragraph)

    doc.build(elements)

    return send_file(
        file_path,
        as_attachment=True
    )

# ===================================
# RUN APPLICATION
# ===================================

if __name__ == "__main__":

    app.run(debug=True)