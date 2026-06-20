import pandas as pd
import numpy as np
import os

# Set seed for reproducibility
np.random.seed(42)

# Lists of first and last names for synthetic data generation
first_names = ["Emma", "Liam", "Olivia", "Noah", "Ava", "Oliver", "Sophia", "Elijah", "Isabella", "James",
               "Mia", "Benjamin", "Charlotte", "Lucas", "Amelia", "Alexander", "Harper", "Mason", "Evelyn", "Michael",
               "Abigail", "Ethan", "Emily", "Daniel", "Elizabeth", "Jacob", "Sofia", "Logan", "Avery", "Jackson",
               "Ella", "Levi", "Madison", "Sebastian", "Scarlett", "Mateo", "Victoria", "Jack", "Aria", "Owen"]
last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
              "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
              "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson",
              "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores"]

departments = ["Software Engineering", "Data Science", "Marketing", "Product Management", "Design"]

def generate_intern_data(n_samples=1000):
    print(f"Generating synthetic data for {n_samples} interns...")
    
    # 1. Names and Departments
    names = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}" for _ in range(n_samples)]
    dept_choices = np.random.choice(departments, size=n_samples, p=[0.35, 0.20, 0.15, 0.15, 0.15])
    
    # Define profiles: 0 = Struggling (12%), 1 = Average (68%), 2 = Excelling (20%)
    profiles = np.random.choice([0, 1, 2], size=n_samples, p=[0.12, 0.68, 0.20])
    
    attendance_rate = []
    task_completion_rate = []
    feedback_rating = []
    missed_deadlines = []
    tickets_raised = []
    
    for p in profiles:
        if p == 0:  # Struggling
            att = np.random.uniform(0.55, 0.82)
            comp = np.random.uniform(0.30, 0.62)
            feed = np.random.uniform(1.2, 3.2)
            missed = np.random.randint(5, 12)
            tickets = np.random.randint(1, 8)
        elif p == 1:  # Average
            att = np.random.uniform(0.82, 0.96)
            comp = np.random.uniform(0.62, 0.88)
            feed = np.random.uniform(3.2, 4.3)
            missed = np.random.randint(1, 5)
            tickets = np.random.randint(3, 14)
        else:  # Excelling
            att = np.random.uniform(0.96, 1.00)
            comp = np.random.uniform(0.88, 1.00)
            feed = np.random.uniform(4.3, 5.0)
            missed = np.random.randint(0, 2)
            tickets = np.random.randint(5, 22)
            
        attendance_rate.append(np.round(att, 3))
        task_completion_rate.append(np.round(comp, 3))
        feedback_rating.append(np.round(feed, 2))
        missed_deadlines.append(missed)
        tickets_raised.append(tickets)
        
    attendance_rate = np.array(attendance_rate)
    task_completion_rate = np.array(task_completion_rate)
    feedback_rating = np.array(feedback_rating)
    missed_deadlines = np.array(missed_deadlines)
    tickets_raised = np.array(tickets_raised)
    
    # 4. Average Task Completion Time (in hours)
    # Dependent on department + performance profile (struggling take longer)
    avg_completion_time = []
    for dept, p in zip(dept_choices, profiles):
        # Base completion times for departments
        if dept == "Software Engineering":
            base_time = 26
        elif dept == "Data Science":
            base_time = 22
        elif dept == "Design":
            base_time = 18
        else: # Marketing/Product
            base_time = 14
            
        # Add profile modifier
        if p == 0:  # Struggling takes longer
            time = np.random.normal(loc=base_time + 10, scale=4)
        elif p == 1:
            time = np.random.normal(loc=base_time, scale=3)
        else:  # Excelling is faster
            time = np.random.normal(loc=base_time - 4, scale=2)
            
        avg_completion_time.append(np.clip(time, 4.0, 60.0))
        
    avg_completion_time = np.round(np.array(avg_completion_time), 1)
    
    # 8. Target: Performance Score (0 - 100)
    # Score formula:
    # 35% task completion rate, 35% feedback, 15% attendance rate, -15% time/missed deadlines
    completion_part = task_completion_rate * 35.0
    feedback_part = (feedback_rating / 5.0) * 35.0
    attendance_part = attendance_rate * 15.0
    
    # time penalty: scale 0 to 8 points
    time_penalty = (avg_completion_time / 60.0) * 8.0
    # missed deadline penalty: scale 0 to 7 points
    deadline_penalty = (missed_deadlines / 15.0) * 7.0
    
    # Base performance score calculation
    performance_score = 10.0 + completion_part + feedback_part + attendance_part - time_penalty - deadline_penalty
    
    # Add random noise
    noise = np.random.normal(loc=0, scale=2.0, size=n_samples)
    performance_score = performance_score + noise
    
    # Clip to [0, 100] and round
    performance_score = np.clip(performance_score, 0.0, 100.0)
    performance_score = np.round(performance_score, 2)
    
    # Create DataFrame
    df = pd.DataFrame({
        "Intern_ID": [f"INT-{i+1:04d}" for i in range(n_samples)],
        "Name": names,
        "Department": dept_choices,
        "Attendance_Rate": attendance_rate,
        "Task_Completion_Rate": task_completion_rate,
        "Average_Task_Completion_Time": avg_completion_time,
        "Missed_Deadlines": missed_deadlines,
        "Support_Tickets_Raised": tickets_raised,
        "Feedback_Rating": feedback_rating,
        "Performance_Score": performance_score
    })
    
    # Determine Performance Category for analytical checks
    # Struggling: < 50, Average: 50-80, Excelling: > 80
    categories = []
    for score in df["Performance_Score"]:
        if score < 50.0:
            categories.append("Struggling")
        elif score <= 80.0:
            categories.append("Average")
        else:
            categories.append("Excelling")
    df["Performance_Category"] = categories
    
    return df

if __name__ == "__main__":
    df = generate_intern_data(1000)
    
    # Output statistics
    print("\nDataset generation completed. Overview:")
    print(df.info())
    print("\nTarget Variable (Performance_Score) Distribution:")
    print(df["Performance_Score"].describe())
    print("\nPerformance Categories:")
    print(df["Performance_Category"].value_counts())
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), "intern_data.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved dataset to: {output_path}")
