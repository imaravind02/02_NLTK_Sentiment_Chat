from flask import Flask, render_template, request
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string
import os

# ---------------------------
# NLTK setup
# ---------------------------
nltk.download('punkt')
nltk.download('punkt_tab') 
nltk.download('stopwords')
nltk.download('vader_lexicon')

# ---------------------------
# Sample Team Chat Data
# ---------------------------
data = [
    # Positive messages
    [1, "2025-09-10 09:12:34", "Alice Wang", "Software Engineer", "Engineering",
     "Morning team! Really enjoyed the sprint review yesterday, great work everyone!", "Text", "", 1001],
    [2, "2025-09-10 09:14:10", "Mark Ruiz", "Project Manager", "Engineering",
     "Yes, great progress. Let’s keep up the momentum!", "Text", "", 1001],
    [6, "2025-09-10 10:07:25", "Alice Wang", "Software Engineer", "Engineering",
     "Thanks, just filled mine out. Really appreciate the new mental health policy.", "Text", "", 1003],
    [8, "2025-09-10 11:17:22", "Megan Tran", "Marketing Manager", "Marketing",
     "Sure David, just sent it to your inbox.", "Text", "", 1004],
    [13, "2025-09-10 16:10:05", "Alice Wang", "Software Engineer", "Engineering",
     "Can we celebrate small wins? It boosts team morale!", "Text", "", 1008],
    [24, "2025-09-11 13:30:10", "Alice Wang", "Software Engineer", "Engineering",
     "Great job on the deployment! Everything works perfectly.", "Text", "", 1015],
    [29, "2025-09-11 16:05:45", "Megan Tran", "Marketing Manager", "Marketing",
     "The client presentation went really well, happy with results.", "Text", "", 1020],
    [36, "2025-09-11 18:45:33", "Megan Tran", "Marketing Manager", "Marketing",
     "The marketing team did an excellent job this week!", "Text", "", 1027],

    # Negative messages (added more)
    [3, "2025-09-10 09:20:55", "Priya Nair", "QA Analyst", "QA",
     "Anyone else feeling burned out with back-to-back releases?", "Text", "", 1002],
    [10, "2025-09-10 14:05:12", "Priya Nair", "QA Analyst", "QA",
     "I’m really stressed about the regression bugs in the new release.", "Text", "", 1006],
    [16, "2025-09-10 17:45:12", "Priya Nair", "QA Analyst", "QA",
     "Some developers haven’t fixed the critical bugs yet. Feeling frustrated.", "Text", "", 1010],
    [20, "2025-09-11 10:15:22", "Jason Lee", "Engineering Lead", "Engineering",
     "Please focus on fixing the critical bugs by today.", "Text", "", 1012],
    [25, "2025-09-11 14:05:55", "Priya Nair", "QA Analyst", "QA",
     "Found several critical issues during testing, need attention.", "Text", "", 1016],
    [30, "2025-09-11 16:45:12", "Jason Lee", "Engineering Lead", "Engineering",
     "We need to optimize the build process to avoid delays.", "Text", "", 1021],
    [33, "2025-09-11 17:45:55", "Mark Ruiz", "Project Manager", "Engineering",
     "Ensure all critical tasks are completed today.", "Text", "", 1024],
    [35, "2025-09-11 18:20:22", "David Kim", "Intern", "Marketing",
     "I need guidance on preparing the campaign report.", "Question", "", 1026],

    # Neutral messages (added more)
    [4, "2025-09-10 09:22:13", "Jason Lee", "Engineering Lead", "Engineering",
     "Thanks for raising that, Priya. We’ll bring this up in today’s stand-up.", "Text", "", 1002],
    [5, "2025-09-10 10:05:07", "Sandra Gomez", "HR Specialist", "HR",
     "Reminder: anonymous satisfaction survey closes Friday!", "Announcement", "", 1003],
    [7, "2025-09-10 11:15:45", "David Kim", "Intern", "Marketing",
     "Can someone help me find the updated brand guide?", "Question", "", 1004],
    [12, "2025-09-10 15:30:22", "Sandra Gomez", "HR Specialist", "HR",
     "HR team will conduct wellness check-ins next week.", "Announcement", "", 1007],
    [14, "2025-09-10 16:15:44", "David Kim", "Intern", "Marketing",
     "The design doc still has some missing parts. Should I wait for approval?", "Question", "", 1009],
    [15, "2025-09-10 16:17:30", "Megan Tran", "Marketing Manager", "Marketing",
     "Please update and share ASAP. We can iterate later.", "Text", "", 1009],
    [21, "2025-09-11 11:45:33", "Sandra Gomez", "HR Specialist", "HR",
     "Friendly reminder: team lunch is on Friday.", "Announcement", "", 1013],
    [22, "2025-09-11 12:05:15", "David Kim", "Intern", "Marketing",
     "I’m confused about the new brand guidelines.", "Text", "", 1014],
    [23, "2025-09-11 12:10:45", "Megan Tran", "Marketing Manager", "Marketing",
     "Please review the social media posts before publishing.", "Text", "", 1014],
    [26, "2025-09-11 14:20:33", "Mark Ruiz", "Project Manager", "Engineering",
     "Team, let’s plan for the next sprint efficiently.", "Text", "", 1017],
    [27, "2025-09-11 15:00:12", "Sandra Gomez", "HR Specialist", "HR",
     "HR policy update has been shared with everyone.", "Announcement", "", 1018],
    [28, "2025-09-11 15:30:22", "David Kim", "Intern", "Marketing",
     "Thanks for helping me understand the new campaign strategy.", "Text", "", 1019],
    [31, "2025-09-11 17:10:05", "Priya Nair", "QA Analyst", "QA",
     "The team support was excellent during testing phase.", "Text", "", 1022],
    [32, "2025-09-11 17:30:44", "Alice Wang", "Software Engineer", "Engineering",
     "Looking forward to the next sprint planning session.", "Text", "", 1023],
    [34, "2025-09-11 18:05:12", "Sandra Gomez", "HR Specialist", "HR",
     "Don’t forget to submit timesheets before Friday.", "Announcement", "", 1025]
]


columns = ["MessageID", "Timestamp", "SenderName", "SenderRole", "Department",
           "MessageText", "MessageType", "Sentiment", "ThreadID"]

df = pd.DataFrame(data, columns=columns)

# ---------------------------
# Sentiment Analysis Setup
# ---------------------------
stop_words = set(stopwords.words('english'))
sia = SentimentIntensityAnalyzer()

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    return " ".join(tokens)

def get_sentiment(text):
    clean = preprocess(text)
    score = sia.polarity_scores(clean)['compound']
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# ---------------------------
# Precompute Sentiment for Dataset
# ---------------------------
df['Sentiment'] = df['MessageText'].apply(get_sentiment)

# ---------------------------
# Flask App
# ---------------------------
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    user_message = ""
    sentiment = ""
    if request.method == 'POST':
        user_message = request.form['message']
        sentiment = get_sentiment(user_message)
    return render_template('index.html', df=df.to_dict(orient='records'), sentiment=sentiment, user_message=user_message)

if __name__ == '__main__':
    # Automatically use the directory of the script as working directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app.run(debug=True)
