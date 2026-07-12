# 🏥 AI Healthcare Analytics System

An AI-powered Healthcare Analytics and Disease Prediction System built using **Flask**, **Machine Learning**, **MySQL**, **Plotly**, and **OpenRouter AI**. The application provides intelligent health risk assessment, interactive analytics dashboards, AI-powered healthcare guidance, and downloadable health reports.

---

## 📌 Project Overview

The Healthcare Analytics System is a full-stack web application that combines machine learning, healthcare analytics, database management, and conversational AI to help users assess their health risks and receive personalized wellness guidance.

The system predicts potential heart disease risk, analyzes lifestyle factors, visualizes healthcare trends, and provides an AI Healthcare Assistant capable of answering symptom-related questions.

---

# ✨ Features

### 🩺 Health Assessment
- Comprehensive health assessment form
- BMI calculation
- Lifestyle risk analysis
- Health score generation
- Personalized health recommendations

### 🤖 AI Healthcare Assistant
- AI-powered chatbot using OpenRouter API
- Symptom awareness
- Preventive healthcare guidance
- Lifestyle recommendations
- Conversation memory

### ❤️ Machine Learning
- Heart disease prediction
- Logistic Regression
- Random Forest Classifier
- Risk classification

### 📊 Analytics Dashboard
- Total assessments
- High / Moderate / Low risk statistics
- Risk distribution charts
- Smoking analysis
- Exercise analysis
- BMI analysis
- Recent high-risk users

### 🗄 Database
- MySQL integration
- Assessment history
- Patient records
- SQL queries

### 📄 Reports
- Downloadable PDF Health Report
- Health score
- ML prediction
- Recommendations

---

# 🛠 Technology Stack

### Frontend
- HTML
- CSS
- JavaScript

### Backend
- Flask
- Python

### Database
- MySQL

### Machine Learning
- Scikit-learn
- Joblib

### AI
- OpenRouter API

### Data Visualization
- Plotly

### Report Generation
- ReportLab

---

# 📂 Project Structure

```text
Healthcare_Analytics_System/
│
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── .gitignore
│
├── models/
│   └── heart_disease_model.pkl
│
├── templates/
│   ├── dashboard.html
│   ├── assessment.html
│   ├── chatbot.html
│   ├── history.html
│   └── about.html
│
├── notebooks/
│
└── screenshots/
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/sunanda-b0/Healthcare-Analytics-System.git
```

Navigate into the project

```bash
cd Healthcare-Analytics-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file and configure:

```env
FLASK_SECRET_KEY=your_secret_key

OPENROUTER_API_KEY=your_openrouter_api_key

MYSQL_HOST=localhost
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=healthcare_db
```

Run the application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

# 📸 Project Screenshots

## 📊 Dashboard

![Dashboard](screenshots/dashboard.png)

---

## 🩺 Health Assessment - Page 1

![Assessment 1](screenshots/Assessmentpage1.png)

---

## 🩺 Health Assessment - Page 2

![Assessment 2](screenshots/Assessmentpage2.png)

---

## 🩺 Health Assessment - Page 3

![Assessment 3](screenshots/Assessmentpage3.png)

---

## 🩺 Health Assessment - Results

![Assessment 4](screenshots/Assessmentpage4.png)

---

## 🤖 AI Healthcare Chatbot

![Chatbot](screenshots/chatbot.png)

---

## 📋 Assessment History

![History](screenshots/history.png)

# 🔮 Future Enhancements

- User Authentication
- Admin Dashboard
- Voice-enabled AI Assistant
- Medicine Recommendation System
- Email Report Generation
- Real-time Health Monitoring
- Mobile Responsive UI

---

# 👨‍💻 Author

**B Sunanda**

Computer Science Engineering (Data Science)

---

# ⭐ If you found this project useful

Please consider giving the repository a **Star**.