import sys
import runpy
import subprocess
import io
from contextlib import redirect_stdout, redirect_stderr
import os
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk


# Try to import customtkinter for modern look
try:
    import customtkinter as ctk
    MODERN_UI = True
    print("CustomTkinter found - Using modern UI")
except ImportError:
    print("CustomTkinter not found - Install with: pip install customtkinter")
    print("Using standard tkinter")
    import tkinter as tk
    from tkinter import ttk
    MODERN_UI = False

class ReceiptOCRApp:
    def __init__(self):
        # Directory configuration
        self.work_dir = Path(__file__).parent
        self.uploads_dir = self.work_dir / "uploads"
        self.temp_dir = self.work_dir / "temp"
        
        # Create necessary directories
        self.uploads_dir.mkdir(exist_ok=True)
        self.temp_dir.mkdir(exist_ok=True)
        
        # Original script paths
        self.paddle_script = self.work_dir / "PaddleOCR.py"
        self.roberta_script = self.work_dir / "roberta.py"
        
        # Verify scripts exist
        if not self.paddle_script.exists():
            messagebox.showerror("Error", f"PaddleOCR.py not found at {self.paddle_script}")
            sys.exit(1)
        if not self.roberta_script.exists():
            messagebox.showerror("Error", f"roberta.py not found at {self.roberta_script}")
            sys.exit(1)
        
        # State variables
        self.selected_image = None
        self.output_directory = ""
        self.processing = False
        
        # Initialize UI
        self.setup_ui()
        
    def setup_ui(self):
        """User interface configuration"""
        
        if MODERN_UI:
            # CustomTkinter configuration
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("blue")
            
            # Main window
            self.root = ctk.CTk()
            self.root.title("Receipt OCR Processor")
            self.root.geometry("800x650")
            self.root.resizable(True, True)
            
        else:
            # Standard Tkinter configuration
            self.root = tk.Tk()
            self.root.title("Receipt OCR Processor")
            self.root.geometry("800x650")
            self.root.configure(bg="#2b2b2b")
            
            # TTK style configuration
            self.style = ttk.Style()
            self.style.theme_use("clam")
            
        self.create_widgets()
        
    def create_widgets(self):
        """Create all interface widgets"""
        
        if MODERN_UI:
            self.create_modern_widgets()
        else:
            self.create_standard_widgets()
            
    def create_modern_widgets(self):
        """Create widgets with CustomTkinter (modern)"""
        
        # Main frame with padding
        main_frame = ctk.CTkFrame(self.root)
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title with style
        title_label = ctk.CTkLabel(
            main_frame, 
            text="Receipt OCR Processor", 
            font=ctk.CTkFont(size=32, weight="bold"),
            text_color="#2196F3"
        )
        title_label.pack(pady=(20, 30))
        
        # Subtitle
        subtitle_label = ctk.CTkLabel(
            main_frame,
            text="AI-powered receipt processing with PaddleOCR and RoBERTa NER",
            font=ctk.CTkFont(size=14),
            text_color="#888888"
        )
        subtitle_label.pack(pady=(0, 30))
        
        # Frame for file selection
        file_frame = ctk.CTkFrame(main_frame)
        file_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(file_frame, text="Select Receipt Image:", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=20, pady=(20, 10))
        
        # Frame for button and file label
        file_select_frame = ctk.CTkFrame(file_frame, fg_color="transparent")
        file_select_frame.pack(fill="x", padx=20, pady=(0, 20))
        
        self.select_image_btn = ctk.CTkButton(
            file_select_frame,
            text="Choose Image File",
            command=self.select_image,
            width=200,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            corner_radius=20
        )
        self.select_image_btn.pack(side="left", padx=(0, 20))
        
        self.image_label = ctk.CTkLabel(
            file_select_frame, 
            text="No image selected", 
            font=ctk.CTkFont(size=12),
            text_color="#888888"
        )
        self.image_label.pack(side="left", fill="x", expand=True)
        
        # Frame for output directory
        output_frame = ctk.CTkFrame(main_frame)
        output_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(output_frame, text="Output Directory (Optional):", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=20, pady=(20, 5))
        
        # Info label
        info_label = ctk.CTkLabel(
            output_frame,
            text="Leave empty to save in the same folder as the input image",
            font=ctk.CTkFont(size=12),
            text_color="#888888"
        )
        info_label.pack(anchor="w", padx=20, pady=(0, 10))
        
        # Frame for input and browse button
        output_select_frame = ctk.CTkFrame(output_frame, fg_color="transparent")
        output_select_frame.pack(fill="x", padx=20, pady=(0, 20))
        
        self.output_entry = ctk.CTkEntry(
            output_select_frame,
            placeholder_text="Optional: C:\\Users\\username\\Desktop\\Output",
            font=ctk.CTkFont(size=12),
            height=40
        )
        self.output_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        self.browse_btn = ctk.CTkButton(
            output_select_frame,
            text="Browse",
            command=self.select_output_directory,
            width=100,
            height=40,
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.browse_btn.pack(side="right")
        
        # Main processing button
        self.process_btn = ctk.CTkButton(
            main_frame,
            text="Start Processing",
            command=self.start_processing,
            width=300,
            height=50,
            font=ctk.CTkFont(size=18, weight="bold"),
            corner_radius=25,
            state="disabled"
        )
        self.process_btn.pack(pady=30)
        
        # Frame for progress
        progress_frame = ctk.CTkFrame(main_frame)
        progress_frame.pack(fill="x", padx=20, pady=10)
        
        self.progress_label = ctk.CTkLabel(
            progress_frame, 
            text="Ready to process", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.progress_label.pack(pady=(20, 10))
        
        self.progress_bar = ctk.CTkProgressBar(
            progress_frame,
            width=400,
            height=20,
            corner_radius=10
        )
        self.progress_bar.pack(pady=(0, 20))
        self.progress_bar.set(0)
        
        # Frame for log
        log_frame = ctk.CTkFrame(main_frame)
        log_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        ctk.CTkLabel(log_frame, text="Processing Log:", 
                    font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=20, pady=(20, 10))
        
        self.log_text = ctk.CTkTextbox(
            log_frame,
            width=700,
            height=200,
            font=ctk.CTkFont(family="Consolas", size=11),
            corner_radius=10
        )
        self.log_text.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        
    def create_standard_widgets(self):
        """Create widgets with standard Tkinter"""
        
        # Color configuration
        bg_color = "#2b2b2b"
        fg_color = "#ffffff"
        button_color = "#2196F3"
        
        # Main frame
        main_frame = tk.Frame(self.root, bg=bg_color)
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(
            main_frame,
            text="Receipt OCR Processor",
            font=("Arial", 24, "bold"),
            bg=bg_color,
            fg="#2196F3"
        )
        title_label.pack(pady=(20, 30))
        
        # File selection
        file_frame = tk.LabelFrame(main_frame, text="Select Image", 
                                  bg=bg_color, fg=fg_color, font=("Arial", 12, "bold"))
        file_frame.pack(fill="x", padx=20, pady=10)
        
        file_inner_frame = tk.Frame(file_frame, bg=bg_color)
        file_inner_frame.pack(fill="x", padx=10, pady=10)
        
        self.select_image_btn = tk.Button(
            file_inner_frame,
            text="Choose Image File",
            command=self.select_image,
            bg=button_color,
            fg="white",
            font=("Arial", 12, "bold"),
            relief="flat",
            padx=20,
            pady=10
        )
        self.select_image_btn.pack(side="left", padx=(0, 10))
        
        self.image_label = tk.Label(
            file_inner_frame,
            text="No image selected",
            bg=bg_color,
            fg="#888888",
            font=("Arial", 10)
        )
        self.image_label.pack(side="left", fill="x", expand=True)
        
        # Output directory
        output_frame = tk.LabelFrame(main_frame, text="Output Directory (Optional)", 
                                   bg=bg_color, fg=fg_color, font=("Arial", 12, "bold"))
        output_frame.pack(fill="x", padx=20, pady=10)
        
        output_inner_frame = tk.Frame(output_frame, bg=bg_color)
        output_inner_frame.pack(fill="x", padx=10, pady=10)
        
        # Info label
        info_label = tk.Label(
            output_inner_frame,
            text="Leave empty to save in the same folder as the input image",
            bg=bg_color,
            fg="#888888",
            font=("Arial", 9, "italic")
        )
        info_label.pack(fill="x", pady=(0, 5))
        
        entry_frame = tk.Frame(output_inner_frame, bg=bg_color)
        entry_frame.pack(fill="x")
        
        self.output_entry = tk.Entry(
            entry_frame,
            font=("Arial", 12),
            bg="#444444",
            fg="white",
            insertbackground="white"
        )
        self.output_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        self.browse_btn = tk.Button(
            entry_frame,
            text="Browse",
            command=self.select_output_directory,
            bg=button_color,
            fg="white",
            font=("Arial", 10, "bold"),
            relief="flat",
            padx=15,
            pady=5
        )
        self.browse_btn.pack(side="right")
        
        # Processing button
        self.process_btn = tk.Button(
            main_frame,
            text="Start Processing",
            command=self.start_processing,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 16, "bold"),
            relief="flat",
            padx=30,
            pady=15,
            state="disabled"
        )
        self.process_btn.pack(pady=30)
        
        # Progress
        progress_frame = tk.LabelFrame(main_frame, text="Progress", 
                                     bg=bg_color, fg=fg_color, font=("Arial", 12, "bold"))
        progress_frame.pack(fill="x", padx=20, pady=10)
        
        self.progress_label = tk.Label(
            progress_frame,
            text="Ready to process",
            bg=bg_color,
            fg=fg_color,
            font=("Arial", 12, "bold")
        )
        self.progress_label.pack(pady=10)
        
        self.progress_bar = ttk.Progressbar(
            progress_frame,
            length=400,
            mode='determinate'
        )
        self.progress_bar.pack(pady=(0, 10))
        
        # Log
        log_frame = tk.LabelFrame(main_frame, text="Processing Log", 
                                bg=bg_color, fg=fg_color, font=("Arial", 12, "bold"))
        log_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Frame for text and scrollbar
        log_inner_frame = tk.Frame(log_frame, bg=bg_color)
        log_inner_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.log_text = tk.Text(
            log_inner_frame,
            font=("Consolas", 10),
            bg="#1a1a1a",
            fg="#00ff00",
            insertbackground="white",
            wrap="word"
        )
        
        scrollbar = tk.Scrollbar(log_inner_frame, command=self.log_text.yview)
        self.log_text.config(yscrollcommand=scrollbar.set)
        
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind events for validation
        self.output_entry.bind('<KeyRelease>', self.validate_inputs)
        
    def select_image(self):
        """Select image file"""
        file_types = [
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.gif"),
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Receipt Image",
            filetypes=file_types
        )
        
        if filename:
            self.selected_image = filename
            # Show only filename (not full path)
            display_name = Path(filename).name
            if len(display_name) > 40:
                display_name = display_name[:37] + "..."
            
            self.image_label.configure(text=f"Selected: {display_name}")
            self.log(f"Image selected: {Path(filename).name}")
            self.validate_inputs()
            
    def select_output_directory(self):
        """Select output directory"""
        directory = filedialog.askdirectory(title="Select Output Directory")
        
        if directory:
            self.output_directory = directory
            if MODERN_UI:
                self.output_entry.delete(0, 'end')
                self.output_entry.insert(0, directory)
            else:
                self.output_entry.delete(0, tk.END)
                self.output_entry.insert(0, directory)
            self.validate_inputs()
            
    def validate_inputs(self, event=None):
        """Validate inputs and enable/disable button - output directory is optional"""
        # Only image is required, output directory is optional
        valid = bool(self.selected_image and not self.processing)
        
        if MODERN_UI:
            if valid:
                self.process_btn.configure(state="normal")
            else:
                self.process_btn.configure(state="disabled")
        else:
            self.process_btn.configure(state="normal" if valid else "disabled")
            
    def log(self, message):
        """Add message to log"""
        timestamp = time.strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}\n"
        
        if MODERN_UI:
            self.log_text.insert("end", log_entry)
            self.log_text.see("end")
        else:
            self.log_text.insert(tk.END, log_entry)
            self.log_text.see(tk.END)
            
        # Update GUI
        self.root.update_idletasks()
        
        # Also print to console
        print(log_entry.strip())
        
    def update_progress(self, percentage, status):
        """Update progress bar and status"""
        if MODERN_UI:
            self.progress_bar.set(percentage / 100.0)
            self.progress_label.configure(text=status)
        else:
            self.progress_bar['value'] = percentage
            self.progress_label.configure(text=status)
            
        self.root.update_idletasks()
        
    def create_temp_script(self, original_script, image_path, output_dir, txt_output_path=None):
        """
        Create a temporary copy of a script with only the paths we need adapted.
        IMPORTANT: For PaddleOCR.py we DO NOT touch local weight dirs (DET_DIR/REC_DIR)
                nor the PaddleOCR(...) initialization. We only update IMG_PATH.
        """
        # Read source
        try:
            with open(original_script, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(original_script, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()

        # Normalize paths
        safe_image_path = str(image_path).replace('\\', '/')
        safe_output_dir = str(output_dir).replace('\\', '/')

        # Patch logic by target script
        name = original_script.name

        if "PaddleOCR.py" in name:
            import re
            # 1) Update only IMG_PATH (leave DET_DIR/REC_DIR and PaddleOCR(...) init untouched)
            img_path_pattern = r'IMG_PATH\s*=\s*.*'
            if re.search(img_path_pattern, content):
                new_img_line = f'IMG_PATH = Path(r"{safe_image_path}")'
                content = re.sub(img_path_pattern, new_img_line, content)

            # 2) Optionally redirect the text output path if present in that script
            if txt_output_path:
                safe_txt_path = str(txt_output_path).replace('\\', '/')
                # Replace a common pattern (adjust only if your PaddleOCR.py uses it)
                content = content.replace(
                    'txt_output_path = SCRIPT_DIR / f"{image_name}_extracted.txt"',
                    f'txt_output_path = Path(r"{safe_txt_path}")'
                )

            # DO NOT touch:
            # - DET_DIR / REC_DIR definitions
            # - ocr = PaddleOCR(...) initialization

        elif "roberta.py" in name and txt_output_path:
            import re
            safe_txt_dir = str(Path(txt_output_path).parent).replace('\\', '/')
            txt_filename = Path(txt_output_path).name

            # Replace TXT_DIR
            txt_dir_pattern = r'TXT_DIR\s*=\s*r?"[^"]+"'
            if re.search(txt_dir_pattern, content):
                content = re.sub(txt_dir_pattern, f'TXT_DIR = r"{safe_txt_dir}"', content)

            # Replace EXCEL_DIR
            excel_dir_pattern = r'EXCEL_DIR\s*=\s*r?"[^"]+"'
            if re.search(excel_dir_pattern, content):
                content = re.sub(excel_dir_pattern, f'EXCEL_DIR = r"{safe_output_dir}"', content)

            # Replace TARGET_FILE
            target_file_pattern = r'TARGET_FILE\s*=\s*"[^"]+"'
            if re.search(target_file_pattern, content):
                content = re.sub(target_file_pattern, f'TARGET_FILE = "{txt_filename}"', content)

        # Clean unicode if you want to keep that safeguard
        content = self.remove_all_unicode_from_code(content)

        # Write temp file
        temp_script = self.temp_dir / f"temp_{original_script.name}"
        try:
            with open(temp_script, 'w', encoding='utf-8') as f:
                f.write(content)
        except UnicodeEncodeError:
            with open(temp_script, 'w', encoding='utf-8', errors='replace') as f:
                f.write(content)

        return temp_script

    
    def remove_all_unicode_from_code(self, code_content):
        """
        Remove ALL emoji and problematic Unicode characters from source code.
        """
        import re
        
        # Remove non-ASCII characters using regex
        # Keep only standard ASCII characters (32-126) plus newline/tab
        clean_content = re.sub(r'[^\x20-\x7E\n\t\r]', '?', code_content)
        
        # Additional cleanup for problematic print statements
        print_pattern = r'print\([^)]*[^\x20-\x7E\n\t\r][^)]*\)'
        clean_content = re.sub(print_pattern, 'print("INFO")', clean_content)
        
        # Cleanup problematic logger statements
        logger_pattern = r'logger\.\w+\([^)]*[^\x20-\x7E\n\t\r][^)]*\)'
        clean_content = re.sub(logger_pattern, 'logger.info("INFO")', clean_content)
        
        # Specific substitutions for common characters
        replacements = {
            '???': 'OK',
            '??': 'ERROR', 
            '??': 'WARNING',
            '???': 'INFO',
            '???': 'DONE'
        }
        
        for old, new in replacements.items():
            clean_content = clean_content.replace(old, new)
        
        return clean_content
        
    def run_script(self, path):
        """
        Execute script at path. If we're in an executable (frozen), run it
        in the same process to avoid relaunching the exe; otherwise use subprocess.
        Returns (stdout, stderr, returncode)
        """
        if getattr(sys, "frozen", False):
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            try:
                with redirect_stdout(buf_out), redirect_stderr(buf_err):
                    runpy.run_path(path, run_name="__main__")
                return buf_out.getvalue(), buf_err.getvalue(), 0
            except Exception as e:
                # capture exception as stderr
                return buf_out.getvalue(), str(e), 1
        else:
            proc = subprocess.run(
                [sys.executable, path],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                cwd=str(self.work_dir)
            )
            return proc.stdout, proc.stderr, proc.returncode


    def process_receipt(self):
        """Process receipt (executed in separate thread)"""
        
        start_total_time = time.time()
        
        try:
            self.log("Starting processing...")
            self.update_progress(5, "Initializing...")
            
            # Copy image to uploads directory
            image_name = Path(self.selected_image).stem
            image_extension = Path(self.selected_image).suffix
            timestamp = int(time.time())
            unique_filename = f"{timestamp}_{image_name}{image_extension}"
            image_path = self.uploads_dir / unique_filename
            
            import shutil
            shutil.copy2(self.selected_image, image_path)
            
            txt_output_path = self.temp_dir / f"{unique_filename[:-4]}_extracted.txt"
            
            # Determine output directory
            if MODERN_UI:
                user_output_dir = self.output_entry.get().strip()
            else:
                user_output_dir = self.output_entry.get().strip()
            
            if user_output_dir:
                output_dir = user_output_dir
            else:
                output_dir = str(Path(self.selected_image).parent)
            
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
            
            # Step 1: PaddleOCR
            self.update_progress(15, "Step 1/2: Running PaddleOCR...")
            temp_paddle = self.create_temp_script(self.paddle_script, str(image_path), output_dir, str(txt_output_path))
            self.update_progress(30, "Step 1/2: Running PaddleOCR...")
            paddle_start = time.time()
            paddle_stdout, paddle_stderr, paddle_rc = self.run_script(str(temp_paddle))
            paddle_time = time.time() - paddle_start
            
            # Log PaddleOCR output and errors for debugging
            if paddle_stdout.strip():
                self.log("PaddleOCR Output:")
                for line in paddle_stdout.strip().split('\n'):
                    self.log(f"  {line}")
            
            if paddle_stderr.strip():
                self.log("PaddleOCR Errors:")
                for line in paddle_stderr.strip().split('\n'):
                    self.log(f"  ERROR: {line}")
            
            if paddle_rc != 0:
                error_details = []
                if paddle_stderr.strip():
                    error_details.append(f"STDERR: {paddle_stderr.strip()}")
                if paddle_stdout.strip():
                    error_details.append(f"STDOUT: {paddle_stdout.strip()}")
                
                full_error = " | ".join(error_details) if error_details else "No error details available"
                safe_error = full_error.encode('ascii', errors='replace').decode('ascii')
                raise Exception(f"PaddleOCR script failed with return code {paddle_rc}: {safe_error}")
            
            self.log(f"Step 1/2: PaddleOCR completed in {paddle_time:.1f}s")

            # Verify text file was created
            if not txt_output_path.exists():
                raise Exception(f"Text file was not created by PaddleOCR script at {txt_output_path}")

            # Step 2: RoBERTa NER
            self.update_progress(60, "Step 2/2: Running RoBERTa NER...")
            temp_roberta = self.create_temp_script(self.roberta_script, str(image_path), output_dir, str(txt_output_path))
            self.update_progress(75, "Step 2/2: Running RoBERTa NER...")
            roberta_start = time.time()
            roberta_stdout, roberta_stderr, roberta_rc = self.run_script(str(temp_roberta))
            roberta_time = time.time() - roberta_start
            
            if roberta_rc != 0:
                safe_error = (roberta_stderr or "Unknown error").encode('ascii', errors='replace').decode('ascii')
                raise Exception(f"RoBERTa script failed with return code {roberta_rc}: {safe_error}")
            
            if roberta_stdout.strip():
                self.log("RoBERTa Output:")
                for line in roberta_stdout.strip().split('\n'):
                    self.log(f"  {line}")
            
            self.log(f"Step 2/2: RoBERTa NER completed in {roberta_time:.1f}s")

            
            # Step 3: Verify Excel
            self.update_progress(90, "Creating Excel file...")
            
            # Search for Excel file in output directory
            excel_files = list(Path(output_dir).glob(f"*{image_name}*.xlsx"))
            if not excel_files:
                excel_files = list(Path(output_dir).glob("*.xlsx"))
            
            if excel_files:
                excel_file = excel_files[-1]  # Take the most recent
                self.log("Excel file created successfully")
                
                # Calculate total time
                total_time = time.time() - start_total_time
                
                # Log performance summary
                self.log(f"Total processing time: {total_time:.1f}s")
                
                self.update_progress(100, "Processing completed successfully!")
                
                # Show success message
                messagebox.showinfo(
                    "Success", 
                    f"Receipt processed successfully!\n\nExcel file created:\n{excel_file}\n\nTotal time: {total_time:.1f}s"
                )
            else:
                raise Exception("Excel file was not created - check RoBERTa script output")
            
        except Exception as e:
            error_time = time.time() - start_total_time
            safe_error = str(e).encode('ascii', errors='replace').decode('ascii')
            self.log(f"ERROR after {error_time:.1f}s: {safe_error}")
            self.update_progress(0, "Processing failed")
            messagebox.showerror("Error", f"Processing failed:\n{safe_error}")
        
        finally:
            # Silent cleanup
            for temp_file in self.temp_dir.glob("temp_*.py"):
                try:
                    temp_file.unlink()
                except Exception:
                    pass
            
            if 'txt_output_path' in locals() and txt_output_path.exists():
                try:
                    txt_output_path.unlink()
                except Exception:
                    pass
            
            # Re-enable UI
            self.processing = False
            self.validate_inputs()
            if MODERN_UI:
                self.process_btn.configure(text="Start Processing")
            else:
                self.process_btn.configure(text="Start Processing")
                
    def start_processing(self):
        """Start processing in separate thread"""
        if self.processing:
            return
            
        if not self.selected_image:
            messagebox.showerror("Error", "Please select an image file first.")
            return
        
        # Verify image exists
        if not Path(self.selected_image).exists():
            messagebox.showerror("Error", f"Selected image file does not exist:\n{self.selected_image}")
            return
        
        # Start processing
        self.processing = True
        self.validate_inputs()
        
        if MODERN_UI:
            self.process_btn.configure(text="Processing...")
        else:
            self.process_btn.configure(text="Processing...")
        
        # Clear log
        if MODERN_UI:
            self.log_text.delete("1.0", "end")
        else:
            self.log_text.delete("1.0", tk.END)
        
        # Execute in separate thread to not block UI
        thread = threading.Thread(target=self.process_receipt)
        thread.daemon = True
        thread.start()
        
    def run(self):
        """Start the application"""
        self.log("Receipt OCR Processor ready!")
        self.log("Select an image to start processing.")
        
        # Center window
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
        
        self.root.mainloop()

def main():
    """Main function"""
    print("Starting Receipt OCR Desktop App with PaddleOCR...")
    
    app = ReceiptOCRApp()
    app.run()

if __name__ == "__main__":
    main()