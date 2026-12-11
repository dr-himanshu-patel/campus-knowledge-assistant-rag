"""Synthetic campus corpus.

I wrote these documents myself to resemble the kind of pages a college
publishes (program info, admissions, student services). They are NOT
copied from any real institution, and the facts in them are made up.
That keeps the repo self-contained and avoids scraping anyone's site.

TODO: swap in a real public corpus later and re-run the evaluation.
The retriever/assistant code should not need to change.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


CORPUS: list[Document] = [
    Document("ai-data-analytics-program", "AI and Data Analytics Program", """
The Artificial Intelligence and Data Analytics program is a two-year diploma
for students who want to work with data and machine learning. Courses cover
Python programming, statistics, data visualization, machine learning,
deep learning, and data engineering. Students complete a capstone project
in the final term with an industry or research partner. Graduates work as
data analysts, machine learning associates, and business intelligence
developers. The program runs at the main campus with in-person labs.
"""),
    Document("admissions-requirements", "Admission Requirements", """
Applicants need a high school diploma with mathematics at the grade 12
level or equivalent. English language proficiency can be shown with an
IELTS score of 6.5 overall or an approved equivalent test. International
applicants must submit credential assessments for education completed
outside the country. Applications open in October for the following fall
intake and close when seats fill. A non-refundable application fee applies.
"""),
    Document("tuition-and-fees", "Tuition and Fees", """
Tuition is charged per term and varies by program. Domestic students pay
lower tuition than international students. Additional fees cover student
services, technology, and health and dental coverage, which students may
opt out of with proof of existing coverage. Tuition deadlines fall before
the first day of classes each term. Late payment may result in removal
from courses. Payment plans are available through the finance office.
"""),
    Document("scholarships", "Scholarships and Bursaries", """
Entrance scholarships are awarded based on academic achievement and do not
require a separate application for most programs. Continuing students can
apply for bursaries based on financial need each winter term. External
scholarships from community organizations are listed on the student portal.
Students should apply early because many awards have limited funding.
The financial aid office runs workshops on scholarship applications.
"""),
    Document("library-services", "Library Services", """
The campus library offers study rooms that students can book online for up
to three hours per day. Librarians provide research help in person and by
chat during opening hours. Students can borrow laptops and calculators
from the front desk with a student card. Interlibrary loans bring in books
from partner institutions within about a week. Quiet study floors are
reserved during exam periods.
"""),
    Document("it-help-desk", "IT Help Desk and Accounts", """
New students receive a network account and email address after accepting
their offer. The IT help desk resets passwords and helps with Wi-Fi,
printing, and learning management system access. Multi-factor authentication
is required for email and the student portal. Printing credits are loaded
each term and can be topped up online. Report lost student cards to the
help desk so building access can be disabled.
"""),
    Document("academic-integrity", "Academic Integrity Policy", """
Students must submit their own work and cite sources for ideas, text, and
code that are not their own. Using unauthorized aids during exams is an
academic offence. Instructors may use text-matching software on assignments.
First offences usually result in a grade penalty and a learning module;
repeat offences can lead to suspension. Students may appeal decisions
through the academic appeals process within fifteen business days.
"""),
    Document("coop-and-careers", "Co-op and Career Services", """
Some programs include a co-operative education work term where students
apply classroom skills with an employer. Career services help with resumes,
mock interviews, and job search strategy. Employers post part-time and
graduate jobs on the campus job board. Students should register for co-op
information sessions in their second term. Work term placements are
competitive and not guaranteed.
"""),
    Document("student-housing", "Student Housing", """
On-campus residence offers single and shared rooms with meal plan options.
Residence applications open in spring and rooms are assigned in order of
application date. Off-campus housing listings are maintained by the
students association. Students signing private leases should read the
rental agreement carefully and document the condition of the unit with
photos at move-in. Residence fees are due before move-in day.
"""),
    Document("exam-schedule", "Exams and Grading", """
Final exams are scheduled during the last two weeks of each term. Students
must bring photo identification to every exam. Deferred exams are granted
only for documented medical or compassionate reasons. Grades are posted to
the student portal within ten business days after exams end. A grade of
fifty percent is the minimum pass in most courses. Students on academic
probation meet with an advisor to plan their next term.
"""),
    Document("accessibility-services", "Accessibility Services", """
Students with disabilities can register with accessibility services to
arrange accommodations such as extra exam time, note-taking support, or
assistive technology. Documentation from a qualified professional is
required for most accommodations. Students should register early in the
term because arrangements take time to set up. Instructors are notified of
approved accommodations without disclosure of diagnosis.
"""),
    Document("research-ethics", "Research Ethics and Capstone Projects", """
Capstone projects involving human participants or personal data require
research ethics review before data collection begins. Students working with
health data must complete privacy training and sign confidentiality
agreements. Industry partners sign a project agreement covering
intellectual property and data ownership. Ethics applications are reviewed
monthly during the academic year. Projects using only public datasets
usually qualify for an exemption.
"""),
]
