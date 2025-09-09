## Call Center Analytics

This project provides analytics for sales person contact centers, focusing on key metrics such as call volume, response times, customer satisfaction, and conversion rates. It enables sales teams to monitor performance, identify trends, and optimize customer interactions for improved sales outcomes.

##### Features
- FastAPI backend for audio analysis
- Google Gemini API for Diarization and Sentiment and emotion detection
- Async processing for efficient API response
- JSON output for easy integration
- Secure data storage and privacy compliance


### To Run

1. Fill out your .env file according to .env.template.
2. Create a venv [env] and pip install -r requirements.txt there and activate it by running <source [env]/bin/activate>.
3. Then Run <uvicorn main:app --host 0.0.0.0 --port [any port]>
4. Follow the public link or localhost link, switch to /docs endpoint and try the /check API. Get result in json format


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