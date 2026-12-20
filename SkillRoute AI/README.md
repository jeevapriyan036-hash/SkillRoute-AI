# SkillRoute AI

**Intelligent Career Path and Skill Gap Recommendation System Using Decision Tree Classification**

SkillRoute AI is a complete, responsive, end-to-end machine learning web application built for student career guidance, live demonstrations, and college project submissions. It uses a genuine **Scikit-learn `DecisionTreeClassifier`** (tuned with 5-fold stratified `GridSearchCV` and persisted via **Joblib**) — with **zero hardcoded if-else classification rules**.

---

## Key Features

1. **10-Factor Interactive Student Assessment**
   - Sliders and dropdowns for Mathematics, Programming, Communication, Problem-Solving, Analytical Thinking, Creativity, Technical Interests, Preferred Working Environment, Academic Performance (with live CGPA estimate), and Teamwork Ability.
   - Quick demo profile presets (`AI/ML`, `UI/UX`, `Cyber`, `Marketing`) for instant live demonstrations.

2. **Genuine Decision Tree Classification (Scikit-learn + Joblib)**
   - Balanced, realistic 2,400-row labelled student career dataset across **8 career categories** with controlled real-world variance and borderline cases.
   - Leakage-free preprocessing: stratified 80/20 train–test split performed **before** fitting `ColumnTransformer` + `OneHotEncoder`.
   - Hyperparameter tuning via 5-fold `StratifiedKFold` `GridSearchCV` (`criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`).
   - Full evaluation metrics: **Accuracy**, **Precision**, **Recall**, **F1-Score** (weighted & macro), **5-Fold CV score**, **Confusion Matrix**, and **per-class classification report**.
   - Model artifacts persisted with **Joblib** (`decision_tree_model.joblib`, `preprocessor.joblib`, `label_encoder.joblib`).

3. **Explainable AI (XAI)**
   - Traces the exact root-to-leaf path followed via `model.decision_path(X)`.
   - Shows each node's feature, threshold, student value, branch direction, sample count, Gini impurity, and local confidence.
   - Displays both **local path feature influence** (for the student's specific prediction) and **global feature importances** across the entire tree.

4. **Skill Gap Analysis**
   - Compares current skills (0–100) against industry benchmarks for **any** of the 8 careers.
   - Interactive **Plotly Radar Chart** & **Grouped Bar Chart**.
   - Categorizes skills as **Strong**, **Moderate Gap**, or **Critical Gap** with targeted study topics.

5. **Personalized 4-Phase Learning Roadmap**
   - Structured, gap-prioritized improvement plan with mini-projects and curated resources.
   - Live topic status tracking (`Not Started`, `In Progress`, `Completed`) persisted in **SQLite**.

6. **What-If Prediction Simulator**
   - Adjust sliders and dropdowns in real time to observe how the trained Decision Tree prediction and confidence shift instantaneously.
   - Save interesting simulated scenarios directly to Prediction History.

7. **Side-by-Side Career Comparison**
   - Compare suitability between any two career categories using real model probabilities, skill benchmark fit, critical gaps, salary range, growth outlook, and a 3-layer **Plotly Radar Overlay**.

8. **Student Dashboard, Profile & Prediction History**
   - SaaS-style sidebar layout in a modern blue, purple, and white theme.
   - Tracks assessment progression trends over time, supports **CSV export**, record deletion, and editable student profiles.

9. **Model Performance Lab**
   - Interactive **Plotly Decision Tree structure** (hover & zoom), high-resolution Matplotlib `plot_tree` PNG, exported text rules, Confusion Matrix heatmap, and **one-click live model retraining**.

---

## Career Categories Supported

- AI and Machine Learning
- Data Science
- Software Development
- Cybersecurity
- UI/UX Design
- Business Analytics
- Digital Marketing
- Cloud Computing

---

## Project Structure

```text
SkillRoute AI/
├── app.py                          # Root Flask entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── backend/
│   ├── __init__.py
│   ├── app.py                      # Flask routes, auth, REST API & validation
│   ├── career_data.py              # Career benchmarks, metadata & 4-phase roadmaps
│   └── ml_service.py               # Joblib model loader, prediction, XAI & gap engine
├── dataset/
│   ├── generate_dataset.py         # Realistic 2,400-row dataset generator
│   └── student_career_dataset.csv  # Labelled training/testing dataset
├── model/
│   ├── train_model.py              # Preprocessing, GridSearchCV tuning & export
│   ├── decision_tree_model.joblib  # Saved DecisionTreeClassifier
│   ├── preprocessor.joblib         # Saved ColumnTransformer + feature metadata
│   ├── label_encoder.joblib        # Saved LabelEncoder
│   ├── model_metrics.json          # Accuracy, precision, recall, F1, CM & importances
│   ├── tree_structure.json         # Node coordinates for interactive Plotly tree
│   └── decision_tree.png           # High-resolution Matplotlib plot_tree diagram
├── database/
│   ├── db.py                       # SQLite schema & CRUD operations
│   ├── seed_data.py                # Demo accounts & realistic seeded records
│   └── skillroute.db               # SQLite database (auto-created on startup)
└── frontend/
    ├── static/
    │   ├── css/style.css           # Modern blue/purple/white SaaS design system
    │   └── js/
    │       ├── main.js             # Sidebar, toasts, sliders & API helper
    │       ├── charts.js           # Reusable Plotly chart builders
    │       ├── assessment.js       # Assessment form validation & demo presets
    │       ├── prediction.js       # XAI charts, What-If simulator & comparison
    │       ├── skill_gap.js        # Skill gap radar & bar charts
    │       └── roadmap.js          # Roadmap progress persistence
    └── templates/
        ├── base.html
        ├── login.html
        ├── dashboard.html
        ├── assessment.html
        ├── prediction.html
        ├── skill_gap.html
        ├── roadmap.html
        ├── model_performance.html
        ├── history.html
        ├── profile.html
        └── error.html
```

---

## Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Regenerate Dataset & Retrain Model
The pre-trained model artifacts are already included in `model/`. To regenerate the dataset and retrain from scratch:
```bash
python model/train_model.py --regenerate
```

### 3. Run the Application
The SQLite database and demo student accounts initialize automatically on first launch:
```bash
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

---

## Demo Student Accounts

All demo accounts share password **`demo123`** (or click any **Instant Demo Account** button on the login screen):

| Student | Email | Department | Typical Focus |
| :--- | :--- | :--- | :--- |
| **Aarav Sharma** | `aarav@skillroute.ai` | Computer Science & AI | AI & Machine Learning |
| **Priya Nair** | `priya@skillroute.ai` | Information Technology | UI/UX Design |
| **Rohan Verma** | `rohan@skillroute.ai` | Cyber & Cloud Engineering | Cybersecurity |

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/assess` | Validate input, run real Decision Tree prediction, save to SQLite |
| `POST` | `/api/predict` | Live What-If prediction (no DB persistence) |
| `POST` | `/api/compare` | Compare two career categories with model probabilities & skill fit |
| `GET` | `/api/skill-gap?career=...` | Skill gap breakdown for any target career |
| `POST` | `/api/roadmap/progress` | Save/update roadmap topic progress in SQLite |
| `DELETE` | `/api/history/<id>` | Delete a saved assessment & prediction record |
| `GET` | `/api/model/metrics` | Return model metrics and interactive tree structure JSON |
| `POST` | `/api/model/retrain` | Retrain the Decision Tree live and hot-reload Joblib artifacts |

---

## Tech Stack

- **Backend**: Python, Flask, Werkzeug (password hashing)
- **Machine Learning**: Scikit-learn (`DecisionTreeClassifier`, `GridSearchCV`, `ColumnTransformer`, `OneHotEncoder`), Pandas, NumPy, Joblib
- **Database**: SQLite3
- **Frontend**: HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, Bootstrap Icons
- **Visualization**: Plotly.js (interactive charts & tree) + Matplotlib (`plot_tree` PNG export)

---

## Troubleshooting

- **Missing model artifacts**: Run `python model/train_model.py` (the app also auto-trains if artifacts are missing on startup).
- **Port 5000 already in use**: Edit the `port` argument in `app.py` or run `flask --app app run --port 5001`.
- **Reset demo database**: Delete `database/skillroute.db` and restart `python app.py`; tables and demo accounts will recreate cleanly.
