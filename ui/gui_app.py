"""
ui/gui_app.py
-------------
Graphical User Interface (GUI) for the Student Placement Prediction System.
Built using ONLY Python standard library Tkinter capabilities.

Features:
- Structured input form for all 11 student features with validation.
- Real-time prediction execution via trained Scikit-learn model.
- Placement probability gauge display.
- Scrollable prediction summary output card.
- Matplotlib visual dashboard launcher button.
"""

import os
import tkinter as tk
from tkinter import ttk, messagebox
from prediction.prediction_system import PlacementPredictor, format_prediction_card
from visualization.dashboard import render_student_dashboard


class StudentPlacementGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Student Placement Prediction & Career Analysis System")
        self.root.geometry("820x720")
        self.root.minsize(780, 680)

        # Load Predictor Engine
        try:
            self.predictor = PlacementPredictor()
        except FileNotFoundError as err:
            messagebox.showerror("Model Load Error", f"{err}\nPlease run 'python main.py' first.")
            self.root.destroy()
            return

        self.entries = {}
        self._build_ui()

    def _build_ui(self):
        # Apply TTK Theme
        style = ttk.Style()
        style.theme_use('clam')

        # Header Title Banner
        header_frame = tk.Frame(self.root, bg="#2C3E50", py=12)
        header_frame.pack(fill="x")

        title_label = tk.Label(
            header_frame,
            text="STUDENT PLACEMENT ANALYZER & CAREER SYSTEM",
            font=("Helvetica", 15, "bold"),
            fg="white",
            bg="#2C3E50"
        )
        title_label.pack()

        subtitle_label = tk.Label(
            header_frame,
            text="7th Semester B.Tech CSE Machine Learning Academic Project",
            font=("Helvetica", 9, "italic"),
            fg="#BDC3C7",
            bg="#2C3E50"
        )
        subtitle_label.pack()

        # Main Container
        main_frame = ttk.Frame(self.root, padding="15 15 15 15")
        main_frame.pack(fill="both", expand=True)

        # Left Column: Input Form Frame
        input_frame = ttk.LabelFrame(main_frame, text=" Student Attributes Input Form ", padding="10")
        input_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        fields = [
            ("CGPA (0 - 10):", "CGPA", "8.2"),
            ("10th Percentage (%):", "10th_Percentage", "85.0"),
            ("12th Percentage (%):", "12th_Percentage", "82.0"),
            ("Active Backlogs (0 - 10):", "Backlogs", "0"),
            ("Coding Skill Score (0-100):", "Coding_Skill_Score", "75.0"),
            ("Comm. Skill Score (0-100):", "Communication_Skill_Score", "70.0"),
            ("Internship (1=Yes, 0=No):", "Internship_Experience", "1"),
            ("Projects Completed (0-10):", "Projects", "3"),
            ("Certifications (0-10):", "Certifications", "2"),
            ("Aptitude Score (0-100):", "Aptitude_Score", "78.0"),
            ("Attendance (%):", "Attendance", "88.0"),
        ]

        for i, (label_text, key, default_val) in enumerate(fields):
            lbl = ttk.Label(input_frame, text=label_text, font=("Helvetica", 9, "bold"))
            lbl.grid(row=i, column=0, sticky="w", pady=3, padx=5)

            if key == "Internship_Experience":
                combo = ttk.Combobox(input_frame, values=["1", "0"], width=12, state="readonly")
                combo.set("1")
                combo.grid(row=i, column=1, sticky="e", pady=3, padx=5)
                self.entries[key] = combo
            else:
                entry = ttk.Entry(input_frame, width=15)
                entry.insert(0, default_val)
                entry.grid(row=i, column=1, sticky="e", pady=3, padx=5)
                self.entries[key] = entry

        # Submit & Reset Action Buttons
        btn_frame = ttk.Frame(input_frame)
        btn_frame.grid(row=len(fields), column=0, columnspan=2, pady=12)

        submit_btn = tk.Button(
            btn_frame,
            text="Predict Placement",
            command=self.on_predict,
            font=("Helvetica", 10, "bold"),
            bg="#2ECC71",
            fg="white",
            activebackground="#27AE60",
            px=15, py=5
        )
        submit_btn.pack(side="left", padx=5)

        clear_btn = tk.Button(
            btn_frame,
            text="Reset Form",
            command=self.on_reset,
            font=("Helvetica", 10),
            bg="#E74C3C",
            fg="white",
            px=10, py=5
        )
        clear_btn.pack(side="left", padx=5)

        # Right Column: Results & Dashboard Output Frame
        output_frame = ttk.LabelFrame(main_frame, text=" Prediction & Career Analysis Output ", padding="10")
        output_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        main_frame.columnconfigure(1, weight=1)

        # Probability Gauge Bar
        gauge_lbl = ttk.Label(output_frame, text="Placement Probability Meter:", font=("Helvetica", 10, "bold"))
        gauge_lbl.pack(anchor="w", pady=(0, 2))

        self.prob_bar = ttk.Progressbar(output_frame, length=300, mode='determinate')
        self.prob_bar.pack(fill="x", pady=2)

        self.prob_text_lbl = ttk.Label(output_frame, text="Probability: --%", font=("Helvetica", 11, "bold"), foreground="#2980B9")
        self.prob_text_lbl.pack(anchor="center", pady=2)

        # Results Text Display Box
        self.result_text = tk.Text(output_frame, wrap="word", font=("Consolas", 9), height=22, width=45)
        self.result_text.pack(fill="both", expand=True, pady=5)

        # Scrollbar for result text
        scrollbar = ttk.Scrollbar(self.result_text, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)

        # Visual Dashboard Launcher Button
        dash_btn = tk.Button(
            output_frame,
            text="Open Visual Matplotlib Dashboard",
            command=self.on_open_dashboard,
            font=("Helvetica", 10, "bold"),
            bg="#3498DB",
            fg="white",
            py=6
        )
        dash_btn.pack(fill="x", pady=5)

        self.last_student_data = None
        self.last_result = None

    def on_predict(self):
        """Collects inputs, validates, runs prediction, and updates GUI output."""
        student_data = {}
        try:
            for key, widget in self.entries.items():
                student_data[key] = float(widget.get().strip())
        except ValueError:
            messagebox.showwarning("Input Error", "Please ensure all fields contain valid numerical values.")
            return

        # Perform prediction
        try:
            result = self.predictor.predict(student_data)
        except ValueError as val_err:
            messagebox.showerror("Validation Error", str(val_err))
            return

        self.last_student_data = student_data
        self.last_result = result

        # Update Progress Bar & Text
        prob = result["placement_probability"]
        self.prob_bar["value"] = prob
        self.prob_text_lbl.config(
            text=f"Placement Probability: {prob:.1f}% ({result['prediction_label']})",
            foreground="#2ECC71" if prob >= 50 else "#E74C3C"
        )

        # Render Formatted Text Output Card
        card_text = format_prediction_card(result)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, card_text)

    def on_open_dashboard(self):
        """Launches Matplotlib visual summary dashboard figure."""
        if not self.last_result:
            messagebox.showinfo("Prediction Required", "Please click 'Predict Placement' first to generate results.")
            return

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        save_path = os.path.join(base_dir, "results", "student_dashboard.png")
        render_student_dashboard(self.last_student_data, self.last_result, show_fig=True, save_path=save_path)

    def on_reset(self):
        """Resets form inputs to defaults."""
        defaults = {
            "CGPA": "8.2", "10th_Percentage": "85.0", "12th_Percentage": "82.0",
            "Backlogs": "0", "Coding_Skill_Score": "75.0", "Communication_Skill_Score": "70.0",
            "Internship_Experience": "1", "Projects": "3", "Certifications": "2",
            "Aptitude_Score": "78.0", "Attendance": "88.0"
        }
        for key, widget in self.entries.items():
            if key == "Internship_Experience":
                widget.set("1")
            else:
                widget.delete(0, tk.END)
                widget.insert(0, defaults.get(key, "0"))
        
        self.result_text.delete("1.0", tk.END)
        self.prob_bar["value"] = 0
        self.prob_text_lbl.config(text="Probability: --%", foreground="#2980B9")


def launch_gui():
    """Launches Tkinter main GUI application loop."""
    root = tk.Tk()
    app = StudentPlacementGUI(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
