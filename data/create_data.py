"""Script to construct and export the University Course Support intent dataset.

Creates train (80%), validation (10%), and test (10%) splits using stratified sampling.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys

# Ensure config can be imported from parent directory
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

DATA_EXAMPLES = [
    # ==================== GRADING (Intent 0) ====================
    ("Why did I lose marks on question 3 of the midterm?", "grading"),
    ("Can I request a regrade for my assignment?", "grading"),
    ("When will my grade be released for Project 1?", "grading"),
    ("Can my assignment be reviewed by the teaching assistant?", "grading"),
    ("Why was my answer marked wrong?", "grading"),
    ("I think there is a grading mistake on my quiz score.", "grading"),
    ("How are final course grades calculated?", "grading"),
    ("What is the grading weight of homework assignments?", "grading"),
    ("Can I get partial credit for problem 2?", "grading"),
    ("Where can I see the rubric used for grading the project?", "grading"),
    ("Is the final exam curved or graded on a fixed scale?", "grading"),
    ("How do I appeal my score on the midterm exam?", "grading"),
    ("Why was I penalized 5 marks for late submission?", "grading"),
    ("My quiz score is missing in the gradebook.", "grading"),
    ("Can I meet with the TA to discuss my assignment grade?", "grading"),
    ("Will there be extra credit opportunities to boost my grade?", "grading"),
    ("What grade do I need on the final to pass the course?", "grading"),
    ("I submitted the correct answer but got zero points.", "grading"),
    ("Is attendance counted towards the final grade?", "grading"),
    ("Can you explain how the grading rubric for Project 2 works?", "grading"),
    ("When will the professor post the midterm exam grades?", "grading"),
    ("I believe my essay was evaluated too harshly.", "grading"),
    ("Why did I get a deduction for code formatting?", "grading"),
    ("Who should I contact regarding an incorrect quiz mark?", "grading"),
    ("Are the lowest two homework scores dropped from grading?", "grading"),
    ("Can I request a grade review for Assignment 3?", "grading"),
    ("How much does the final project contribute to the overall grade?", "grading"),
    ("My grade on the portal shows an incomplete, why?", "grading"),
    ("Is there a deadline to submit regrade requests?", "grading"),
    ("Why was my test marked zero even though I submitted?", "grading"),
    ("What is the letter grade scale for an 85 percent total?", "grading"),
    ("Can I ask for a regrade if the TA made a calculation error?", "grading"),
    ("Where are the grading criteria documented?", "grading"),
    ("Why did I lose points for not commenting my code?", "grading"),
    ("Will my quiz be regraded after the answer key correction?", "grading"),
    ("How long does it take for a regrade request to be processed?", "grading"),
    ("Do quizzes count for 20 percent of the grade?", "grading"),
    ("I want to discuss my marks with the instructor.", "grading"),
    ("Why did my group partner receive a different grade than me?", "grading"),
    ("Is participation graded every week?", "grading"),
    ("Why was marks deducted on my lab report?", "grading"),
    ("Can I submit extra work to improve my grade?", "grading"),
    ("How do I check my current grade percentage?", "grading"),
    ("Was question 4 on the exam marked with partial marks?", "grading"),
    ("Who grades the programming assignments, professor or TA?", "grading"),
    ("Can I dispute the marks given on the oral presentation?", "grading"),
    ("What happens if my regrade request is rejected?", "grading"),
    ("Can I see the average and median grade for the midterm?", "grading"),
    ("My homework 4 grade seems wrong according to the rubric.", "grading"),
    ("Is there any penalty if my regrade request is found invalid?", "grading"),
    ("Are grades posted on Canvas or the course website?", "grading"),
    ("How many marks is the final project worth?", "grading"),
    ("Why did I get marked down on the algorithm design section?", "grading"),
    ("Can you clarify the grading policy on late work?", "grading"),
    ("Can I get an extension on the regrade deadline?", "grading"),
    ("Did the instructor finish grading the makeup exams?", "grading"),
    ("Why was my submission marked as plagiarized when it is my code?", "grading"),
    ("Where do I submit my regrade form?", "grading"),
    ("Is the grading scheme available on the syllabus?", "grading"),
    ("How does peer review impact my assignment score?", "grading"),

    # ==================== DEADLINES (Intent 1) ====================
    ("When is the assignment due?", "deadlines"),
    ("What is the project deadline?", "deadlines"),
    ("When should I submit Project 2?", "deadlines"),
    ("When is the last day to submit the homework?", "deadlines"),
    ("Can you tell me the submission date for Lab 3?", "deadlines"),
    ("What time is Assignment 1 due tonight?", "deadlines"),
    ("Is the project deadline midnight or 11:59 PM?", "deadlines"),
    ("When is the deadline for the final exam report?", "deadlines"),
    ("Can I get a deadline extension due to medical illness?", "deadlines"),
    ("What is the late submission policy if I submit after the deadline?", "deadlines"),
    ("When is the quiz closing date?", "deadlines"),
    ("Is there a grace period after the assignment deadline?", "deadlines"),
    ("When do we need to submit our project proposal?", "deadlines"),
    ("What is the cutoff date for submitting Project 3?", "deadlines"),
    ("Has the homework deadline been extended by the professor?", "deadlines"),
    ("What is the due date for the midterm practice set?", "deadlines"),
    ("Can I submit my assignment two days late with a penalty?", "deadlines"),
    ("When is the final draft of the research paper due?", "deadlines"),
    ("What is the deadline to form project teams?", "deadlines"),
    ("At what time does the submission link close for Homework 2?", "deadlines"),
    ("Is the deadline for Project 1 this Friday or next Monday?", "deadlines"),
    ("What date is the term paper due?", "deadlines"),
    ("When is the deadline to drop the course without penalty?", "deadlines"),
    ("How many late days do we have for assignments this semester?", "deadlines"),
    ("Is there an extension on the lab submission due to server outage?", "deadlines"),
    ("When is the deadline for the reading response?", "deadlines"),
    ("What is the due date for Milestone 1?", "deadlines"),
    ("Can I turn in the assignment tomorrow morning without penalty?", "deadlines"),
    ("When does the online quiz expire?", "deadlines"),
    ("What is the deadline for regrade submissions?", "deadlines"),
    ("When is the presentation slides submission deadline?", "deadlines"),
    ("Does the deadline follow Eastern Time or Pacific Time?", "deadlines"),
    ("When is the peer evaluation submission due?", "deadlines"),
    ("Are homework submissions accepted after the due date?", "deadlines"),
    ("What is the final cutoff for late submissions on Project 4?", "deadlines"),
    ("When must we submit our code repository link?", "deadlines"),
    ("Can an extension be granted for religious holidays?", "deadlines"),
    ("When is the deadline to submit the lab demo video?", "deadlines"),
    ("Is Assignment 5 due before or after spring break?", "deadlines"),
    ("What is the exact deadline timestamp for the midterm take-home?", "deadlines"),
    ("When is the final code check-in deadline?", "deadlines"),
    ("Will there be any deadline extensions for Project 2?", "deadlines"),
    ("How long do I have to submit after the portal opens?", "deadlines"),
    ("What date is the group progress report due?", "deadlines"),
    ("When is the deadline to apply for incomplete grade?", "deadlines"),
    ("Is the project submission due at 5 PM or 11:59 PM?", "deadlines"),
    ("When is the due date for Quiz 4?", "deadlines"),
    ("Can I use my free late pass on Project 3 deadline?", "deadlines"),
    ("What is the absolute deadline for all coursework this semester?", "deadlines"),
    ("When do I have to submit my team member evaluation?", "deadlines"),
    ("What is the deadline to submit makeup labs?", "deadlines"),
    ("Did the instructor push the deadline back to Sunday?", "deadlines"),
    ("When is the submission deadline for the extra credit task?", "deadlines"),
    ("Is the project milestone due this week?", "deadlines"),
    ("When is the deadline for submitting homework solutions?", "deadlines"),
    ("What time will the portal close for Lab 5?", "deadlines"),
    ("Can I submit my work 10 minutes past the deadline?", "deadlines"),
    ("When are draft submissions due for peer review?", "deadlines"),
    ("What is the deadline to sign up for exam time slots?", "deadlines"),
    ("Is the final project due on the last day of classes?", "deadlines"),

    # ==================== TECHNICAL (Intent 2) ====================
    ("The LMS isn't working.", "technical"),
    ("I cannot log into the course website.", "technical"),
    ("The submission portal is broken.", "technical"),
    ("I cannot upload my assignment file.", "technical"),
    ("The course website gives me an internal server error.", "technical"),
    ("I am getting a 403 Forbidden error when trying to access lecture slides.", "technical"),
    ("The video player for the recorded lecture is not loading.", "technical"),
    ("My file upload keeps failing with a network timeout.", "technical"),
    ("The portal says file size exceeds maximum limit of 25MB.", "technical"),
    ("How do I reset my password for the course portal?", "technical"),
    ("The auto-grader script is failing with an execution error.", "technical"),
    ("I cannot access the GitHub classroom repository link.", "technical"),
    ("The online quiz froze and won't let me submit my answers.", "technical"),
    ("Why is the submission button disabled on Canvas?", "technical"),
    ("I get a 500 error every time I click on Assignment 2.", "technical"),
    ("The discussion board forum is not loading on my browser.", "technical"),
    ("My login credentials are not accepted on the LMS portal.", "technical"),
    ("The autograder test suite timed out on my code.", "technical"),
    ("I cannot download the starter code zip file from the website.", "technical"),
    ("My assignment submission shows as corrupted on the portal.", "technical"),
    ("Two-factor authentication is not sending me the verification code.", "technical"),
    ("The course website seems to be down for maintenance.", "technical"),
    ("I cannot connect to the university VPN to access lab servers.", "technical"),
    ("The autograder environment has an outdated version of Python.", "technical"),
    ("I am stuck on an infinite loading spinner on the submission page.", "technical"),
    ("The portal rejected my PDF submission saying invalid format.", "technical"),
    ("How do I fix the permission denied error in the submission directory?", "technical"),
    ("The course Zoom link says meeting ID is invalid.", "technical"),
    ("I submitted my file but the portal shows zero bytes uploaded.", "technical"),
    ("The autograder gives a memory limit exceeded error.", "technical"),
    ("I cannot see the course page on my student dashboard.", "technical"),
    ("My account has been locked due to too many failed login attempts.", "technical"),
    ("The quiz page crashed in the middle of my test.", "technical"),
    ("I get an SSL certificate error when opening the course site.", "technical"),
    ("The submission portal does not accept zip archives.", "technical"),
    ("Why is the lab server refusing my SSH connection?", "technical"),
    ("I cannot submit because the webpage throws a JavaScript error.", "technical"),
    ("The browser says the connection to the university portal is insecure.", "technical"),
    ("Where do I report a bug with the online submission system?", "technical"),
    ("The code autograder fails to compile my C++ file.", "technical"),
    ("I cannot view the feedback PDF attached to my graded assignment.", "technical"),
    ("The LMS mobile app is not syncing with my desktop view.", "technical"),
    ("My uploaded file disappeared from the submission confirmation page.", "technical"),
    ("How do I clear my cache to fix the broken portal page?", "technical"),
    ("The university SSO single sign-on page is giving a timeout.", "technical"),
    ("I am unable to clone the course repository over HTTPS.", "technical"),
    ("Why does the portal say session expired while I was typing my quiz?", "technical"),
    ("The autograder container ran out of disk space.", "technical"),
    ("I cannot open the syllabus PDF document on the website.", "technical"),
    ("The file upload progress bar gets stuck at 99 percent.", "technical"),
    ("Can IT support help me reset my course website access?", "technical"),
    ("Why can't I access the lab virtual machine?", "technical"),
    ("The submission page shows a blank white screen.", "technical"),
    ("I lost my quiz responses because the portal logged me out.", "technical"),
    ("The auto-grading runner threw a segfault on test case 1.", "technical"),
    ("How can I upload multiple files if the portal only takes one?", "technical"),
    ("The course calendar is not syncing with my Google Calendar.", "technical"),
    ("The web portal shows an error code 502 Bad Gateway.", "technical"),
    ("I cannot play the lecture audio on Chrome or Firefox.", "technical"),
    ("My submission was rejected because the filename contained spaces.", "technical"),

    # ==================== GENERAL (Intent 3) ====================
    ("Tell me about this course.", "general"),
    ("Where can I find course information?", "general"),
    ("What topics does this course cover?", "general"),
    ("I need general information about the course.", "general"),
    ("What are the prerequisites for enrolling in this class?", "general"),
    ("When and where are the professor's office hours held?", "general"),
    ("Who is the primary instructor for this course?", "general"),
    ("What textbook is required for this course?", "general"),
    ("Can I audit this class without taking exams?", "general"),
    ("Where are the TA office hours located?", "general"),
    ("What is the attendance policy for lectures and discussion sections?", "general"),
    ("How do I contact the instructor or teaching assistants?", "general"),
    ("Is attendance mandatory for all lab sessions?", "general"),
    ("Where can I read the full course syllabus?", "general"),
    ("What programming languages will we be using this semester?", "general"),
    ("Are lectures recorded and posted online for remote viewing?", "general"),
    ("Can I take this course as pass/fail instead of a letter grade?", "general"),
    ("What are the main learning objectives of this course?", "general"),
    ("How many credit hours is this computer engineering course?", "general"),
    ("Can non-majors enroll in this class?", "general"),
    ("Where is the lecture hall for Monday classes?", "general"),
    ("Are there discussion sections every Friday?", "general"),
    ("What is the policy on academic integrity and collaboration?", "general"),
    ("Can I work with a partner on course assignments?", "general"),
    ("What software or IDE do we need to install for the labs?", "general"),
    ("How often are homework assignments given?", "general"),
    ("Is there a midterm exam or only a final project?", "general"),
    ("Where can I find sample exams from previous semesters?", "general"),
    ("Can I switch to a different lab section?", "general"),
    ("What is the instructor's email address?", "general"),
    ("Is the textbook available in the university library?", "general"),
    ("What should I do if I have to miss a lecture?", "general"),
    ("Are there tutoring services available for this class?", "general"),
    ("What happens during the first week of class?", "general"),
    ("Can high school AP credits waive the prerequisite?", "general"),
    ("How many students are enrolled in this lecture?", "general"),
    ("Where can I find the weekly reading assignments?", "general"),
    ("What is the policy regarding laptop use in class?", "general"),
    ("Is there a course discord or Slack channel for students?", "general"),
    ("Who are the teaching assistants for this semester?", "general"),
    ("What topics will be covered on the midterm exam?", "general"),
    ("Can I enroll if I am currently on the waitlist?", "general"),
    ("What edition of the textbook do we need to purchase?", "general"),
    ("How is the course schedule structured across the semester?", "general"),
    ("Are there any guest lectures scheduled this term?", "general"),
    ("Where do I find the slides from yesterday's lecture?", "general"),
    ("What background knowledge is assumed for this class?", "general"),
    ("Can I get permission to take this course concurrently with the prerequisite?", "general"),
    ("Does this course count toward the Computer Engineering degree requirements?", "general"),
    ("Where do we meet for the lab session this Wednesday?", "general"),
    ("Is there a dress code or safety requirement for the hardware lab?", "general"),
    ("What is the policy on using AI tools like ChatGPT for homework?", "general"),
    ("Are office hours held in person or over Zoom?", "general"),
    ("How many projects will we complete throughout the semester?", "general"),
    ("What should I do if I need disability accommodations?", "general"),
    ("Can I bring a cheat sheet to the midterm exam?", "general"),
    ("Where is the instructor's physical office on campus?", "general"),
    ("What are the expectations for classroom participation?", "general"),
    ("Will there be review sessions before the final exam?", "general"),
    ("Can I view the course syllabus before officially registering?", "general")
]

def generate_and_split_data():
    """Generates the dataset and creates stratified train (80%), val (10%), test (10%) splits."""
    df = pd.DataFrame(DATA_EXAMPLES, columns=["text", "intent"])
    print(f"Total dataset size: {len(df)} examples across {df['intent'].nunique()} classes.")
    print("Class distribution:\n", df["intent"].value_counts())

    # Stratified split: First 80% train, 20% temp
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["intent"]
    )

    # Split temp 50/50 -> 10% validation, 10% test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["intent"]
    )

    # Ensure output directories exist
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_path = config.DATA_DIR / "train.csv"
    val_path = config.DATA_DIR / "val.csv"
    test_path = config.DATA_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("-" * 60)
    print(f"Train split saved to : {train_path} ({len(train_df)} samples, ~{len(train_df)/len(df)*100:.1f}%)")
    print(f"Val split saved to   : {val_path} ({len(val_df)} samples, ~{len(val_df)/len(df)*100:.1f}%)")
    print(f"Test split saved to  : {test_path} ({len(test_df)} samples, ~{len(test_df)/len(df)*100:.1f}%)")
    print("-" * 60)

    return train_path, val_path, test_path

if __name__ == "__main__":
    generate_and_split_data()
