"""Domain tools for University Course Support agents.

Implements the 4 required tools:
1. search_docs(query)
2. check_deadline(course_or_assignment)
3. search_grading_policy(query)
4. search_technical_docs(query)

Each tool includes rich docstrings and type annotations so LangChain and the LLM
understand when and how to invoke them. Includes execution tracking for Streamlit UI diagnostics.
"""

from typing import Any, Dict, Optional
from langchain_core.tools import tool

# Global tracker recording the last executed tool for Streamlit sidebar diagnostics
LAST_TOOL_CALL: Dict[str, Any] = {
    "name": "None",
    "args": {},
    "result": "",
}


def record_tool_call(name: str, args: Dict[str, Any], result: str) -> None:
    """Records tool execution metadata for the UI sidebar."""
    global LAST_TOOL_CALL
    LAST_TOOL_CALL["name"] = name
    LAST_TOOL_CALL["args"] = args
    # Truncate long results for clean UI display
    LAST_TOOL_CALL["result"] = (result[:120] + "...") if len(result) > 120 else result


# ==============================================================================
# 1. DEADLINE TOOL
# ==============================================================================
DEADLINE_DATABASE = {
    "project 1": {
        "due_date": "October 1, 2026 at 11:59 PM EST",
        "grace_period": "1 hour grace period for network delays",
        "late_penalty": "10% deduction per day, maximum 3 days late",
        "portal": "Canvas Course Portal -> Assignments -> Project 1",
    },
    "project 2": {
        "due_date": "October 20, 2026 at 11:59 PM EST",
        "grace_period": "None. Strict cutoff.",
        "late_penalty": "15% deduction per day, maximum 2 days late",
        "portal": "Canvas Course Portal -> Assignments -> Project 2",
    },
    "project 3": {
        "due_date": "November 15, 2026 at 11:59 PM EST",
        "grace_period": "30 minutes grace period",
        "late_penalty": "15% deduction per day, maximum 2 days late",
        "portal": "Canvas Course Portal -> Assignments -> Project 3",
    },
    "final project": {
        "due_date": "December 10, 2026 at 5:00 PM EST",
        "grace_period": "No grace period. No late submissions accepted.",
        "late_penalty": "Not accepted after deadline (0 score)",
        "portal": "GitHub Classroom repository submission",
    },
    "homework 1": {
        "due_date": "September 15, 2026 at 11:59 PM EST",
        "grace_period": "None",
        "late_penalty": "5% deduction per day up to 2 days",
        "portal": "Gradescope",
    },
    "homework 2": {
        "due_date": "October 5, 2026 at 11:59 PM EST",
        "grace_period": "None",
        "late_penalty": "5% deduction per day up to 2 days",
        "portal": "Gradescope",
    },
    "midterm exam": {
        "due_date": "October 25, 2026 from 10:00 AM to 12:00 PM EST",
        "grace_period": "Must be in classroom by 9:55 AM",
        "late_penalty": "No makeup exams without Dean of Students approval",
        "portal": "In-person in Lecture Hall 101",
    },
}


@tool
def check_deadline(course_or_assignment: str) -> str:
    """Checks the exact due date, deadline timestamp, grace period, and late penalty

    for a specified assignment, project, homework, or exam.
    Input should be the assignment name, e.g. 'Project 1', 'Project 2', 'Homework 1', or 'midterm'.
    """
    key = course_or_assignment.lower().strip()

    # Search for matching assignment in local database
    matched_entry = None
    for assignment_name, info in DEADLINE_DATABASE.items():
        if assignment_name in key or key in assignment_name:
            matched_entry = (assignment_name, info)
            break

    if matched_entry:
        name, info = matched_entry
        res = (
            f"Official Deadline for {name.title()}:\n"
            f"- Due Date: {info['due_date']}\n"
            f"- Submission Location: {info['portal']}\n"
            f"- Grace Period: {info['grace_period']}\n"
            f"- Late Policy: {info['late_penalty']}"
        )
    else:
        # Fallback list of upcoming deadlines
        available = ", ".join([k.title() for k in DEADLINE_DATABASE.keys()])
        res = (
            f"No specific deadline record found matching '{course_or_assignment}'.\n"
            f"Available assignments in database: {available}.\n"
            f"Standard policy: All homework assignments are due at 11:59 PM EST on designated Mondays."
        )

    record_tool_call("check_deadline", {"course_or_assignment": course_or_assignment}, res)
    return res


# ==============================================================================
# 2. GRADING POLICY TOOL
# ==============================================================================
GRADING_POLICIES = {
    "regrade": (
        "Official Regrade Policy:\n"
        "1. Regrade requests must be submitted through Gradescope within 7 calendar days of grade publication.\n"
        "2. The request must include a specific, professional justification referencing the published grading rubric.\n"
        "3. Entire questions will be re-evaluated; final scores may increase, decrease, or remain unchanged.\n"
        "4. Regrade requests sent directly via email to the instructor or TAs will not be processed."
    ),
    "breakdown": (
        "Course Grade Weighting Breakdown:\n"
        "- Programming Projects (3 projects): 35% total\n"
        "- Midterm Exam: 20%\n"
        "- Final Exam: 25%\n"
        "- Homework Assignments (lowest dropped): 15%\n"
        "- Lecture & Lab Attendance / Participation: 5%\n"
        "Grading Scale: A (93-100), A- (90-92), B+ (87-89), B (83-86), B- (80-82), C (70-79), F (<60)."
    ),
    "late penalty": (
        "Official Late Submission Deductions:\n"
        "- Day 1 (1-24 hours late): 10% penalty on total possible points.\n"
        "- Day 2 (25-48 hours late): 20% penalty.\n"
        "- Day 3 (49-72 hours late): 30% penalty.\n"
        "- Beyond 72 hours: 0 points awarded. No submissions accepted after solution release."
    ),
    "partial credit": (
        "Partial Credit Policy:\n"
        "- Coding assignments: Test suites award points incrementally per passing unit test.\n"
        "- Syntax/compilation errors that prevent compilation receive a maximum of 20% partial marks.\n"
        "- Written exam problems: Clear mathematical derivation steps receive partial credit even if final numerical answer is wrong."
    ),
}


@tool
def search_grading_policy(query: str) -> str:
    """Searches official university grading policies, grade weight breakdowns,

    regrade procedures, regrade deadlines, partial credit rules, and late penalties.
    Input should be a query string such as 'regrade policy', 'grade breakdown', or 'late penalty'.
    """
    q = query.lower()
    matched = []
    for topic, text in GRADING_POLICIES.items():
        if topic in q or any(word in q for word in topic.split()):
            matched.append(text)

    if matched:
        res = "\n\n".join(matched)
    else:
        res = (
            "General Grading Overview:\n"
            "- Final letter grades follow standard percentage cutoffs (A >= 90%, B >= 80%, C >= 70%).\n"
            "- Regrades must be submitted within 7 days via Gradescope.\n"
            "- Contact the Head TA during office hours for rubric inquiries."
        )

    record_tool_call("search_grading_policy", {"query": query}, res)
    return res


# ==============================================================================
# 3. TECHNICAL DOCUMENTATION TOOL
# ==============================================================================
TECHNICAL_TROUBLESHOOTING = {
    "login": (
        "Troubleshooting Login & Access Issues:\n"
        "1. Ensure you are using your official University Single Sign-On (SSO) email (e.g., student@university.edu).\n"
        "2. Clear browser cache and cookies or open an Incognito / Private browsing window.\n"
        "3. Ensure your Duo / 2-Factor Authentication session hasn't expired.\n"
        "4. If still locked out, visit https://it.university.edu/password-reset or contact helpdesk@university.edu."
    ),
    "upload": (
        "Troubleshooting File Upload Failures:\n"
        "1. Max file size limit on the submission portal is 25 MB.\n"
        "2. Required format: Zip archive (.zip) containing only source code files, or PDF for reports.\n"
        "3. Ensure the filename does NOT contain special characters or spaces (use 'project1_submission.zip').\n"
        "4. Do NOT include compiled binaries (.exe, .o) or .git folders in the zip file."
    ),
    "lms": (
        "LMS / Portal 500 & Internal Server Errors:\n"
        "1. Check university IT status page at https://status.university.edu for scheduled outages.\n"
        "2. If LMS gives a 500 error, disconnect from VPN and reload with Ctrl+F5.\n"
        "3. If a submission deadline is within 30 minutes, email your zipped code directly to the Head TA with a timestamped screenshot of the error."
    ),
    "autograder": (
        "Autograder & Server Execution Errors:\n"
        "1. The autograder environment runs Ubuntu 24.04 with Python 3.12 and GCC 13.\n"
        "2. Per-test timeout limit is 30 seconds; infinite loops result in a Time Limit Exceeded (TLE) error.\n"
        "3. Memory limit is 512 MB per run; memory leaks result in SIGKILL."
    ),
}


@tool
def search_technical_docs(query: str) -> str:
    """Searches technical support documentation for course platforms, LMS/Canvas login errors,

    file upload limitations, portal 500 errors, VPN issues, and autograder failures.
    Input should be a query describing the technical issue, e.g. 'cannot upload assignment' or 'LMS not working'.
    """
    q = query.lower()
    matched = []
    for topic, text in TECHNICAL_TROUBLESHOOTING.items():
        if topic in q or any(word in q for word in topic.split()):
            matched.append(text)

    if matched:
        res = "\n\n".join(matched)
    else:
        res = (
            "General Technical Support Guide:\n"
            "- Verify network connectivity and disconnect from unauthorized VPNs.\n"
            "- Clear browser cache and restart your browser.\n"
            "- University IT Helpdesk: phone 555-0199 or email helpdesk@university.edu (Open 24/7)."
        )

    record_tool_call("search_technical_docs", {"query": query}, res)
    return res


# ==============================================================================
# 4. GENERAL COURSE DOCUMENTATION SEARCH TOOL
# ==============================================================================
COURSE_INFO_DOCS = {
    "office hours": (
        "Instructor & TA Office Hours:\n"
        "- Professor Alan Turing: Tuesdays & Thursdays 2:00 PM - 4:00 PM (Room 402 Computer Science Bldg & Zoom).\n"
        "- Head TA Grace Hopper: Mondays & Wednesdays 10:00 AM - 12:00 PM (Lab 204).\n"
        "- TA Claude Shannon: Fridays 1:00 PM - 3:00 PM (Virtual via Discord/Zoom)."
    ),
    "prerequisites": (
        "Course Prerequisites:\n"
        "- Required: Introduction to Computer Systems (CS 201) with a grade of C or better.\n"
        "- Required: Data Structures and Algorithms (CS 210).\n"
        "- Strongly Recommended: Proficiency in Python and C/C++."
    ),
    "textbook": (
        "Required Textbooks and Materials:\n"
        "- 'Computer Systems: A Programmer's Perspective' (3rd Edition) by Bryant & O'Hallaron.\n"
        "- All required supplementary lecture notes are available as free PDFs on the course website.\n"
        "- Physical copies are on reserve at the Science & Engineering Library."
    ),
    "syllabus": (
        "Course Overview & Key Topics:\n"
        "- Weeks 1-4: Machine-level representations of programs, assembly, and processors.\n"
        "- Weeks 5-8: Memory hierarchy, caching, virtual memory, and dynamic memory allocation.\n"
        "- Weeks 9-12: Exceptional control flow, processes, signals, and system calls.\n"
        "- Weeks 13-15: Concurrent programming, threads, synchronization, and network applications."
    ),
}


@tool
def search_docs(query: str) -> str:
    """Searches general course documentation, syllabus information, prerequisites,

    office hours, instructor contact info, textbook requirements, and lecture schedules.
    Input should be a query string such as 'office hours', 'textbook', or 'syllabus'.
    """
    q = query.lower()
    matched = []
    for topic, text in COURSE_INFO_DOCS.items():
        if topic in q or any(word in q for word in topic.split()):
            matched.append(text)

    if matched:
        res = "\n\n".join(matched)
    else:
        res = (
            "General Course Information:\n"
            "- Course: CS 301 - Advanced Computer Systems & Engineering.\n"
            "- Lectures: Mondays and Wednesdays 10:00 AM - 11:30 AM in Auditorium Hall A.\n"
            "- Syllabus and lecture slides are updated weekly on the course website."
        )

    record_tool_call("search_docs", {"query": query}, res)
    return res


# Grouping all tools in a list for agents to bind
ALL_TOOLS = [
    check_deadline,
    search_grading_policy,
    search_technical_docs,
    search_docs,
]
