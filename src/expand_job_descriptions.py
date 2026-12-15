
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/synthetic/job_descriptions.csv")

job_descriptions = {
    "JOB_001": """
We are looking for a Data Scientist to analyse complex datasets and develop
data-driven solutions that support business decisions. The successful
candidate will work with structured and unstructured data, identify useful
patterns, and communicate findings to technical and non-technical teams.

Responsibilities include collecting, cleaning, validating, and exploring
data from multiple sources. You will perform exploratory data analysis,
identify trends, investigate anomalies, and select suitable statistical
methods. You will develop predictive models for classification, regression,
forecasting, and other business problems. You will evaluate model performance
using appropriate metrics and explain the strengths and limitations of each
approach. You will also create visualisations and reports that make analytical
results understandable to stakeholders.

Candidates should have a bachelor's or master's degree in Data Science,
Computer Science, Statistics, Mathematics, or a related discipline.
Practical knowledge of Python and SQL is required. Experience with pandas,
NumPy, scikit-learn, statistics, data visualisation, and machine learning
is expected. Familiarity with Jupyter notebooks, Git, and database systems
will be beneficial.

The ideal candidate has strong analytical thinking, problem-solving,
communication, and teamwork skills. You should be comfortable documenting
experiments, explaining assumptions, and working with imperfect datasets.
Experience with cloud platforms, big data technologies, or dashboard tools
is an advantage.

You will collaborate with data engineers, software developers, product
teams, and business stakeholders. The role requires curiosity, attention
to detail, and a responsible approach to data quality and model evaluation.
""",

    "JOB_002": """
We are seeking a Data Engineer to design, build, and maintain reliable
data pipelines and infrastructure. The role focuses on making data
available, consistent, secure, and suitable for analytics and machine
learning applications. You will work with large datasets and support
the movement of information between operational systems, databases,
and analytical platforms.

Responsibilities include developing batch and streaming data pipelines,
integrating data from APIs and relational databases, and transforming
raw data into well-structured datasets. You will monitor pipeline
performance, investigate failures, improve processing efficiency, and
maintain data quality checks. You will also design database tables,
optimise SQL queries, document data workflows, and support dependable
data storage and access.

Candidates should have a bachelor's or master's degree in Computer
Science, Information Technology, Data Engineering, or a related field.
Strong Python and SQL skills are required. Experience with PostgreSQL
or other relational databases, Apache Spark, ETL or ELT processes,
and Git is expected. Familiarity with distributed systems, data
warehouses, and cloud storage is beneficial.

Knowledge of Apache Kafka, workflow orchestration tools, Docker,
and cloud platforms such as AWS, Azure, or Google Cloud is an advantage.
The successful candidate should understand data modelling, schema
design, error handling, and basic security practices.

You should be able to solve technical problems systematically,
communicate clearly, and collaborate with analysts, data scientists,
and software engineers. Attention to reliability, maintainability,
documentation, and reproducibility is important. The role offers
opportunities to improve data architecture and support business
decisions through trustworthy data.
""",

    "JOB_003": """
We are hiring a Software Engineer to design, implement, test, and
maintain software applications. The successful candidate will contribute
to reliable products, write maintainable code, and work with a team
through the software development lifecycle. You will help translate
product requirements into technical solutions and improve existing
applications.

Responsibilities include analysing requirements, designing software
components, implementing features, debugging issues, and reviewing
code. You will write unit and integration tests, investigate defects,
and improve application performance and reliability. You will use
version control to manage changes and participate in code reviews,
technical discussions, and sprint planning. You may also contribute
to API development, database integration, and deployment workflows.

Candidates should have a bachelor's or master's degree in Computer
Science, Software Engineering, or a related discipline. Strong
programming fundamentals and experience with at least one language
such as Python, Java, or JavaScript are required. Understanding of
data structures, algorithms, object-oriented programming, and
relational databases is expected.

Experience with Git, REST APIs, testing frameworks, and software
debugging is beneficial. Familiarity with web technologies, Linux,
Docker, and continuous integration tools will be an advantage.
Knowledge of secure coding practices and common software design
principles is also useful.

The ideal candidate is curious, adaptable, and able to communicate
technical ideas clearly. You should be comfortable learning new
technologies, working independently on assigned tasks, and
collaborating with designers, testers, product managers, and
other developers. We value readable code, thoughtful problem-solving,
documentation, and a willingness to improve through feedback.
""",

    "JOB_004": """
We are looking for a Machine Learning Engineer to develop, deploy,
and maintain machine learning systems. The role combines software
engineering and applied machine learning to turn experimental models
into reliable applications. You will work with data scientists and
engineers to build solutions that can operate consistently in
production environments.

Responsibilities include preparing datasets, developing training
pipelines, selecting suitable algorithms, and evaluating model
performance. You will implement classification, regression,
recommendation, or forecasting solutions according to project needs.
You will improve model quality through feature engineering,
hyperparameter tuning, validation, and error analysis. You will
also package models, build inference services, monitor deployed
systems, and investigate changes in model performance.

Candidates should have a bachelor's or master's degree in Computer
Science, Artificial Intelligence, Machine Learning, or a related
field. Strong Python programming skills and practical knowledge
of machine learning concepts are required. Experience with
scikit-learn, NumPy, pandas, and at least one deep learning
framework such as PyTorch or TensorFlow is expected.

Knowledge of statistics, data structures, APIs, SQL, and Git
is important. Familiarity with Docker, cloud infrastructure,
experiment tracking, model serving, and automated workflows
will be beneficial. Experience with monitoring, reproducibility,
and model versioning is an advantage.

The ideal candidate can communicate technical trade-offs,
write maintainable code, and work effectively across teams.
You should understand that model performance, data quality,
latency, scalability, and reliability all matter when deploying
machine learning solutions. A careful experimental approach
and willingness to learn are essential.
""",

    "JOB_005": """
We are seeking a Web Developer to build and maintain responsive,
accessible, and user-friendly web applications. You will work
on website features, application interfaces, and integrations
that provide a consistent experience across browsers and devices.
The role involves both implementing new functionality and
improving existing web services.

Responsibilities include developing user interfaces, writing
maintainable application code, integrating backend services,
and testing functionality across different screen sizes.
You will work with HTML, CSS, and JavaScript to create interactive
pages and reusable components. You will connect applications
to REST APIs, handle data returned from servers, investigate
browser issues, and improve page performance. You will also
participate in code reviews, debugging, documentation, and
the deployment of web application updates.

Candidates should have a bachelor's degree or equivalent
background in Computer Science, Web Development, or a related
field. Practical knowledge of HTML, CSS, JavaScript, and
responsive design is required. Experience with a framework
such as React or another modern frontend library is expected.
Understanding of browser behaviour, accessibility, and
basic user experience principles is important.

Knowledge of Python or another backend language, SQL,
REST APIs, Git, and Linux will be beneficial. Familiarity
with testing tools, package managers, build systems, and
deployment platforms is an advantage. Experience with
performance optimisation and secure web development is useful.

The ideal candidate is detail-oriented, creative, and
comfortable solving problems collaboratively. You should
be able to understand requirements, communicate progress,
and adapt to changing priorities. You will work with
designers, backend developers, and product stakeholders
to deliver reliable and maintainable web experiences.
""",

    "JOB_006": """
We are looking for a Cybersecurity Analyst to help protect
systems, networks, applications, and organisational data.
The successful candidate will identify security risks,
investigate suspicious activity, and support the implementation
of effective security controls. You will contribute to
preventive security practices as well as incident response.

Responsibilities include monitoring security alerts,
reviewing system and network logs, assessing vulnerabilities,
and investigating potential incidents. You will support
security assessments, document findings, and recommend
practical remediation measures. You may assist with
penetration testing activities, firewall configuration,
access control reviews, and security policy implementation.
You will also help maintain incident records, prepare
reports, and communicate risks to relevant technical teams.

Candidates should have a bachelor's degree or equivalent
background in Cybersecurity, Computer Science, Information
Technology, or a related field. Knowledge of networking,
operating systems, Linux, and information security principles
is required. Understanding of firewalls, vulnerability
assessment, incident response, and basic threat analysis
is expected.

Practical scripting knowledge in Python or a similar
language is beneficial. Familiarity with network security
tools, security monitoring platforms, penetration testing
methods, and log analysis will be an advantage. Knowledge
of encryption, authentication, access management, and
security frameworks is useful.

The ideal candidate has strong analytical skills,
attention to detail, and a responsible approach to
handling security information. You should be able to
investigate problems methodically, document evidence,
and work with infrastructure and software teams.
Clear communication, professional judgement, and
continuous learning are important in this role.
"""
}


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    missing_ids = set(job_descriptions) - set(df["job_id"])
    if missing_ids:
        raise ValueError(f"Missing job IDs in CSV: {missing_ids}")

    # Update only the job_description column.
    for job_id, description in job_descriptions.items():
        df.loc[df["job_id"] == job_id, "job_description"] = (
            " ".join(description.split())
        )

    df["word_count"] = df["job_description"].fillna("").str.split().str.len()

    invalid = df[~df["word_count"].between(200, 400)]
    if not invalid.empty:
        print("Some JDs are outside the required word range:")
        print(invalid[["job_id", "job_title", "word_count"]].to_string(index=False))
        raise ValueError("Fix the JD word counts before continuing.")

    # Remove the temporary validation column before saving.
    df.drop(columns=["word_count"], inplace=True)
    df.to_csv(DATA_PATH, index=False)

    check = pd.read_csv(DATA_PATH)
    check["word_count"] = check["job_description"].fillna("").str.split().str.len()

    print("\nUpdated Job Descriptions:")
    print(check[["job_id", "job_title", "word_count"]].to_string(index=False))
    print("\nAll JDs are within 200–400 words.")
    print(f"Saved: {DATA_PATH}")


if __name__ == "__main__":
    main()
