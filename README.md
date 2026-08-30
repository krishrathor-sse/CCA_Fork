## Call Center Analytics

This project provides analytics for sales person contact centers, focusing on key metrics such as call volume, response times, customer satisfaction, and conversion rates. It enables sales teams to monitor performance, identify trends, and optimize customer interactions for improved sales outcomes.

## Tech Stack

- Python 3.12 + FastAPI + uvicorn
- Google Gemini 2.5 (flash/pro/lite) via langchain-google-genai
- MongoDB (motor async driver)
- AWS S3 + CodeDeploy
- Docker

##### Features
    - FastAPI backend for audio analysis
    - Google Gemini API for Diarization and Sentiment and emotion detection
    - Async processing for efficient API response
    - JSON output for easy integration
    - Secure data storage and privacy compliance


### To Run

#### Terminal 1: Start the backend Server

    1. Fill out your .env file according to .env.template.
    2. Create a venv [env] and pip install -r requirements.txt there and activate it by running <source [env]/bin/activate>.
    3. Then Run <uvicorn app.main:app --host 0.0.0.0 --port [any port]>
    4. Follow the public link or localhost link, switch to /docs endpoint and try the /check API. Get result in json format

#### Terminal 2: Start the Frontend Server

    1.  Open a **new terminal window**.
    2.  Navigate **into the `frontend` directory**:
        ```bash
        cd frontend
        ```
    3.  Start the simple Python web server on port `8001`:
        ```bash
        # For Python 3
        python -m http.server 8001
        ```
    4.  Keep this terminal running as well.

##### How to Test the Code

    1.  Open your web browser (Chrome, Firefox, Edge) and navigate to:
        **`http://localhost:8001`**

    2.  You should see the DialogIQ homepage.
    3.  Use the form to upload an audio file (.mp3, .wav, etc.).
    4.  Click the "Analyze Call" button to process the audio.
    5.  Once the analysis is complete, the results will be displayed on the page.
    6.  Navigate through the different tabs to view the script adherence details, the scoring questionnaire, and to use the interactive "Ask Specific Questions" chat.


### File Descriptions
- **main.py**: FastAPI application entry point; defines API endpoints for audio analysis.
- **requirements.txt**: Lists Python dependencies required to run the project.
- **.env.template**: Template for environment variables needed for configuration.
- **README.md**: Project overview, setup instructions, and documentation.
- **config.ini**: Contains path details for various temp file creation 

##### app/src Directory
- **CCgemini.py**: Contains core logic for integrating with the Google Gemini API, including functions for speaker diarization, sentiment analysis, and emotion detection on audio files. Handles API requests and processes responses to extract relevant analytics.
- **Helper.py**: Provides utility functions to support audio processing and data handling, such as file validation, audio format conversion, and helper methods used throughout the application.
- **logger.py**: Provides centralized logging for the application. Includes `InfoLogger` for general events and `ErrorLogger` for error handling, with log files stored in the `logs/` directory.

##### notebook Directory
- **cc.ipynb**: Jupyter notebook demonstrating usage of the API for audio analytics. Includes example requests, response parsing, and visualization of key metrics such as call duration, sentiment trends, and speaker activity. Useful for experimentation, prototyping, and showcasing project capabilities.

##### Frontend Directory
- **index.html**: Main HTML file for the web interface; provides the structure for uploading audio files and displaying analysis results.
- **app.js**: Handles frontend logic, including form submission, API requests, and dynamic updates to the UI based on analysis results.
- **style.css**: Contains styles for the web interface, ensuring a clean and responsive user experience.
- **assets/**: Directory for static assets such as images, icons, and audio samples used in the frontend.