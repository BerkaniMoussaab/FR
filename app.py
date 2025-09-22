from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
import sqlite3
import cv2
import face_recognition
import os
import numpy as np
from PIL import Image
import datetime
import json
import base64
import io
import traceback

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# ========== DATABASE INIT ==========
def init_db():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()

    # Employees table
    c.execute('''CREATE TABLE IF NOT EXISTS employees
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  name TEXT UNIQUE,
                  face_encoding BLOB NOT NULL,
                  registration_date TEXT NOT NULL,
                  is_unknown INTEGER DEFAULT 0,
                  image BLOB)''')  # store image blob for unknown faces

    # Attendance table
    c.execute('''CREATE TABLE IF NOT EXISTS attendance
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  employee_id INTEGER,
                  date TEXT NOT NULL,
                  time TEXT NOT NULL,
                  status TEXT DEFAULT 'present',
                  FOREIGN KEY (employee_id) REFERENCES employees (id))''')

    # Indexes
    c.execute('''CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date)''')
    c.execute('''CREATE INDEX IF NOT EXISTS idx_attendance_employee ON attendance(employee_id)''')

    conn.commit()
    conn.close()


# ========== ARABIC TRANSLATIONS ==========
arabic_translations = {
    'title': 'نظام الحضور والانصراف',
    'register_employee': 'تسجيل موظف جديد',
    'mark_attendance': 'تسجيل الحضور',
    'mark_departure': 'تسجيل الانصراف',
    'employee_name': 'اسم الموظف:',
    'save_employee': 'حفظ الموظف',
    'start_camera': 'تشغيل الكاميرا',
    'mark_attendance_btn': 'تسجيل الحضور',
    'attendance_history': 'سجل الحضور',
    'name': 'الاسم',
    'date': 'التاريخ',
    'time': 'الوقت',
    'status': 'الحالة',
    'close': 'إغلاق',
    'back': 'رجوع',
    'no_face_found': 'لم يتم العثور على وجه',
    'face_registered': 'تم تسجيل الوجه بنجاح',
    'attendance_marked': 'تم تسجيل الحضور',
    'departure_marked': 'تم تسجيل الانصراف',
    'employee_not_found': 'الموظف غير موجود',
    'camera_error': 'خطأ في الكاميرا',
    'welcome': 'مرحباً بك في نظام الحضور والانصراف',
    'instructions': 'اختر أحد الخيارات أدناه للمتابعة',
    'auto_registering': 'جاري تسجيل الموظف تلقائياً...',
    'auto_attendance': 'جاري التعرف على الوجه تلقائياً...',
    'face_detected': 'تم اكتشاف الوجه',
    'unknown_face': 'وجه غير معروف - يرجى التسجيل',
    'ready_for_attendance': 'جاهز لتسجيل الحضور...',
    'attendance_completed': 'تم تسجيل الحضور',
    'please_enter_name': 'يرجى إدخال اسمك',
    'present': 'حاضر',
    'late': 'متأخر',
    'absent': 'غائب',
    'unknown': 'غير معروف',
    'today_summary': 'ملخص اليوم',
    'total_employees': 'إجمالي الموظفين',
    'present_today': 'الحضور اليوم',
    'absent_today': 'الغياب اليوم'
}

# ========== COLOR SCHEME ==========
COLORS = {
    'primary': '#3498db',
    'secondary': '#2ecc71',
    'accent': '#e74c3c',
    'background': '#f5f5f5',
    'dark_bg': '#2c3e50',
    'text': '#333333',
    'light_text': '#ffffff',
    'warning': '#f39c12',
    'success': '#27ae60'
}

# ========== FACE VALIDATION FUNCTIONS ==========
def is_valid_face(face_image, min_face_size=100, max_aspect_ratio=1.8):
    """
    Validate if the detected region is likely a real face
    """
    height, width = face_image.shape[:2]
    
    # Check minimum face size
    if height < min_face_size or width < min_face_size:
        return False, "الوجه صغير جداً"
    
    # Check aspect ratio (faces are roughly square-ish)
    aspect_ratio = width / height
    if aspect_ratio > max_aspect_ratio or aspect_ratio < (1/max_aspect_ratio):
        return False, "نسبة الأبعاد غير طبيعية للوجه"
    
    # Check for sufficient contrast
    contrast = np.std(face_image)
    if contrast < 30:  # Low contrast
        return False, "التفاصيل غير واضحة - تحسين الإضاءة"
    
    # Check brightness (avoid over/under exposed faces)
    brightness = np.mean(face_image)
    if brightness < 50 or brightness > 200:
        return False, "الإضاءة غير مناسبة"
    
    return True, "الوجه صالح"

def validate_face_detection(rgb_image, min_confidence=0.7):
    """
    Comprehensive face validation with multiple checks
    """
    # Try different detection methods
    try:
        face_locations_cnn = face_recognition.face_locations(rgb_image, model='cnn')
    except:
        face_locations_cnn = []
    
    face_locations_hog = face_recognition.face_locations(rgb_image)
    
    # Prefer CNN results as they're more accurate
    face_locations = face_locations_cnn if face_locations_cnn else face_locations_hog
    
    if not face_locations:
        return None, "لم يتم اكتشاف أي وجه"
    
    # Get the most prominent face (largest area)
    main_face = max(face_locations, key=lambda loc: (loc[2]-loc[0])*(loc[1]-loc[3]))
    
    # Additional validation checks
    top, right, bottom, left = main_face
    face_region = rgb_image[top:bottom, left:right]
    
    # Validate face quality
    is_valid, error_msg = is_valid_face(face_region)
    
    if not is_valid:
        return None, error_msg
    
    # Sharpness check (simple Laplacian variance)
    try:
        gray = cv2.cvtColor(face_region, cv2.COLOR_RGB2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 100:
            return None, "الصورة غير واضحة - يرجى تثبيت الكاميرا"
    except:
        pass  # Skip sharpness check if OpenCV fails
    
    return main_face, None

# ========== ROUTES ==========
@app.route('/')
def index():
    return render_template('index.html', translations=arabic_translations, colors=COLORS)

@app.route('/register')
def register_employee():
    return render_template('register.html', translations=arabic_translations, colors=COLORS)

@app.route('/attendance')
def mark_attendance():
    return render_template('attendance.html', translations=arabic_translations, colors=COLORS)

@app.route('/history')
def attendance_history():
    return render_template('history.html', translations=arabic_translations, colors=COLORS)

@app.route('/unknown_faces')
def unknown_faces_page():
    return render_template('unknown_faces.html', translations=arabic_translations, colors=COLORS)

@app.route('/employees')
def employees_page():
    return render_template('employees.html', translations=arabic_translations, colors=COLORS)

# ========== API: SUMMARY ==========
@app.route('/api/summary')
def get_summary():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()

    # Total employees
    c.execute("SELECT COUNT(*) FROM employees WHERE is_unknown=0")
    total = c.fetchone()[0]

    today = datetime.datetime.now().strftime("%Y-%m-%d")

    # Present today
    c.execute("SELECT COUNT(DISTINCT employee_id) FROM attendance WHERE date=?", (today,))
    present = c.fetchone()[0]

    conn.close()
    return jsonify({
        'total': total,
        'present': present,
        'absent': total - present
    })

# ========== API: REGISTER EMPLOYEE ==========
@app.route('/api/register_employee', methods=['POST'])
def api_register_employee():
    try:
        data = request.get_json()

        if not data:
            return jsonify({'error': 'Invalid JSON data received'}), 400

        name = data.get('name')
        image_data = data.get('image')

        if not name or not image_data:
            return jsonify({'error': 'Name and image required'}), 400

        # Handle base64 image
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        try:
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
        except:
            return jsonify({'error': 'Invalid image data'}), 400

        if image.mode != 'RGB':
            image = image.convert('RGB')

        rgb_image = np.array(image)
        
        # Enhanced face detection with validation
        main_face, error_msg = validate_face_detection(rgb_image)
        if error_msg:
            return jsonify({'error': error_msg}), 400

        face_encodings = face_recognition.face_encodings(rgb_image, [main_face])

        if len(face_encodings) == 0:
            return jsonify({'error': arabic_translations['no_face_found']}), 400

        encoding = face_encodings[0]

        # Save encoding as .npy blob
        buf = io.BytesIO()
        np.save(buf, encoding, allow_pickle=False)
        encoding_blob = buf.getvalue()

        registration_date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        c.execute("SELECT id FROM employees WHERE name=?", (name,))
        if c.fetchone():
            conn.close()
            return jsonify({'error': 'موظف بهذا الاسم مسجل مسبقاً'}), 400

        c.execute("INSERT INTO employees (name, face_encoding, registration_date, is_unknown) VALUES (?, ?, ?, 0)",
                  (name, encoding_blob, registration_date))
        conn.commit()
        conn.close()

        return jsonify({'success': arabic_translations['face_registered']})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f"حدث خطأ أثناء حفظ الموظف: {str(e)}"}), 500

@app.route('/api/employee_image/<int:employee_id>')
def get_employee_image(employee_id):
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute("SELECT image FROM employees WHERE id = ?", (employee_id,))
    row = c.fetchone()
    conn.close()

    if row and row[0]:
        return send_file(io.BytesIO(row[0]), mimetype='image/jpeg')
    else:
        return "No image", 404

@app.route('/api/employees')
def get_all_employees():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()

    # Fetch all employees including known and unknown
    c.execute("SELECT id, name, registration_date, image, is_unknown FROM employees")
    rows = c.fetchall()
    conn.close()

    result = []
    for row in rows:
        emp_id, name, reg_date, img_blob, is_unknown = row
        img_base64 = None

        # If image exists, convert to base64
        if img_blob:
            img_base64 = f"data:image/jpeg;base64,{base64.b64encode(img_blob).decode('utf-8')}"
        else:
            # Placeholder for known employees with no saved photo
            img_base64 = "/static/images/placeholder.png"

        result.append({
            'id': emp_id,
            'name': name if name else arabic_translations['unknown'],
            'registration_date': reg_date,
            'image': img_base64,
            'is_unknown': bool(is_unknown)
        })

    return jsonify(result)

# ========== API: MARK ATTENDANCE ==========
@app.route('/api/mark_attendance', methods=['POST'])
def api_mark_attendance():
    try:
        data = request.get_json()
        image_data = data.get('image')

        if not image_data:
            return jsonify({'error': 'Image required'}), 400

        # Decode base64 image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)

        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')

        rgb_image = np.array(image)

        # Enhanced face detection with validation
        main_face, error_msg = validate_face_detection(rgb_image)
        if error_msg:
            return jsonify({'error': error_msg}), 400

        face_encodings = face_recognition.face_encodings(rgb_image, [main_face])

        if len(face_encodings) == 0:
            return jsonify({'error': arabic_translations['no_face_found']}), 400

        unknown_face_encoding = face_encodings[0]

        # Load known employees
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        c.execute("SELECT id, name, face_encoding FROM employees WHERE is_unknown=0")
        records = c.fetchall()

        known_face_encodings = []
        known_face_ids = []
        known_face_names = []

        for r in records:
            emp_id = r[0]
            emp_name = r[1]
            blob = r[2]
            try:
                arr = np.load(io.BytesIO(blob), allow_pickle=False)
            except:
                arr = np.frombuffer(blob, dtype=np.float64)
            known_face_encodings.append(arr)
            known_face_ids.append(emp_id)
            known_face_names.append(emp_name)

        # Try to match with known employees
        name = "غير معروف"
        employee_id = None

        if len(known_face_encodings) > 0:
            matches = face_recognition.compare_faces(known_face_encodings, unknown_face_encoding, tolerance=0.6)
            if True in matches:
                face_distances = face_recognition.face_distance(known_face_encodings, unknown_face_encoding)
                best_match_index = np.argmin(face_distances)
                if face_distances[best_match_index] < 0.6:
                    name = known_face_names[best_match_index]
                    employee_id = known_face_ids[best_match_index]

        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        current_date = datetime.datetime.now().strftime("%Y-%m-%d")

        # ✅ If it's a known employee
        if employee_id is not None:
            # Prevent duplicate attendance
            c.execute("SELECT id FROM attendance WHERE employee_id=? AND date=?", (employee_id, current_date))
            if not c.fetchone():
                status = "late" if datetime.datetime.now().hour >= 9 else "present"
                c.execute("INSERT INTO attendance (employee_id, date, time, status) VALUES (?, ?, ?, ?)",
                          (employee_id, current_date, current_time, status))
                conn.commit()

            conn.close()
            return jsonify({'success': f"{arabic_translations['attendance_marked']} - {name}"})

        # =========================
        # ✅ Handle new unknown face
        # =========================

        # Step 1: Load existing unknown faces
        c.execute("SELECT id, face_encoding FROM employees WHERE is_unknown=1")
        unknown_records = c.fetchall()

        duplicate_unknown_id = None
        for u in unknown_records:
            u_id, u_blob = u
            try:
                u_encoding = np.load(io.BytesIO(u_blob), allow_pickle=False)
            except:
                u_encoding = np.frombuffer(u_blob, dtype=np.float64)

            # Compare with tighter tolerance (0.5 to avoid false positives)
            distance = face_recognition.face_distance([u_encoding], unknown_face_encoding)[0]
            if distance < 0.5:
                duplicate_unknown_id = u_id
                break

        if duplicate_unknown_id:
            # 🔹 Use existing unknown record
            c.execute("SELECT id FROM attendance WHERE employee_id=? AND date=?", (duplicate_unknown_id, current_date))
            if not c.fetchone():
                c.execute("INSERT INTO attendance (employee_id, date, time, status) VALUES (?, ?, ?, ?)",
                          (duplicate_unknown_id, current_date, current_time, 'unknown'))
                conn.commit()

            conn.close()
            return jsonify({
                'unknown_face': True,
                'message': 'وجه غير معروف موجود مسبقاً',
                'existing_unknown_id': duplicate_unknown_id
            })

        # Step 2: If no match found → insert new unknown
        buf = io.BytesIO()
        np.save(buf, unknown_face_encoding, allow_pickle=False)
        face_encoding_blob = buf.getvalue()

        image_stream = io.BytesIO()
        image.save(image_stream, format='JPEG')
        image_blob = image_stream.getvalue()

        c.execute("""
            INSERT INTO employees (name, face_encoding, registration_date, is_unknown, image) 
            VALUES (?, ?, ?, ?, ?)
        """, (None, face_encoding_blob, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 1, image_blob))
        conn.commit()
        new_emp_id = c.lastrowid

        # Mark attendance for unknown immediately
        c.execute("INSERT INTO attendance (employee_id, date, time, status) VALUES (?, ?, ?, ?)",
                  (new_emp_id, current_date, current_time, 'unknown'))
        conn.commit()

        conn.close()
        return jsonify({
            'unknown_face': True,
            'message': arabic_translations['unknown_face'],
            'new_unknown_id': new_emp_id
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f"حدث خطأ أثناء التسجيل: {str(e)}"}), 500

# ========== API: HISTORY ==========
@app.route('/api/history')
def get_history():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    filter_date = request.args.get('date')

    if filter_date:
        c.execute('''
        SELECT e.id, e.name, a.date, a.time, a.status 
        FROM attendance a 
        JOIN employees e ON a.employee_id = e.id 
        WHERE a.date = ? AND e.name IS NOT NULL
        ORDER BY a.date DESC, a.time DESC
    ''', (filter_date,))
    else:
        c.execute('''
        SELECT e.id, e.name, a.date, a.time, a.status 
        FROM attendance a 
        JOIN employees e ON a.employee_id = e.id 
        WHERE e.name IS NOT NULL
        ORDER BY a.date DESC, a.time DESC
        ''')

    records = c.fetchall()
    conn.close()

    translated_records = []
    for record in records:
        employee_id, name, date, time, status = record

        # Translate status to Arabic
        if status == "present":
            status = arabic_translations['present']
        elif status == "late":
            status = arabic_translations['late']
        elif status == "absent":
            status = arabic_translations['absent']
        elif status == "unknown":
            status = arabic_translations['unknown']

        # Build record with employee ID included
        translated_records.append([employee_id, name, date, time, status])

    return jsonify(translated_records)

# ========== API: UNKNOWN FACES ==========
@app.route('/api/unknown_faces')
def get_unknown_faces():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute("SELECT id, image, registration_date FROM employees WHERE is_unknown=1")
    unknowns = c.fetchall()
    conn.close()

    result = []
    for row in unknowns:
        emp_id, img_blob, reg_date = row
        img_base64 = base64.b64encode(img_blob).decode('utf-8')
        result.append({
            'id': emp_id,
            'image': f"data:image/jpeg;base64,{img_base64}",
            'registration_date': reg_date
        })
    return jsonify(result)

# ========== API: ASSIGN NAME TO UNKNOWN ==========
@app.route('/api/assign_name', methods=['POST'])
def assign_name():
    data = request.get_json()
    emp_id = data.get('id')
    name = data.get('name')

    if not emp_id or not name:
        return jsonify({'error': 'ID and name are required'}), 400

    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute("UPDATE employees SET name=?, is_unknown=0 WHERE id=?", (name, emp_id))
    conn.commit()
    conn.close()

    return jsonify({'success': f"تم تحديث اسم الموظف إلى {name}"})

@app.route('/api/last_attendance', methods=['GET'])
def api_last_attendance():
    try:
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        # Join attendance with employees to get the employee name
        c.execute("""
            SELECT a.id, a.employee_id, e.name, a.date, a.time
            FROM attendance a
            LEFT JOIN employees e ON e.id = a.employee_id
            ORDER BY a.id DESC
            LIMIT 1
        """)
        
        last_record = c.fetchone()
        conn.close()
        
        if last_record:
            # Combine date and time for easier display
            timestamp = f"{last_record[3]} {last_record[4]}"
            return jsonify({
                'id': last_record[0],
                'employee_id': last_record[1],
                'name': last_record[2] or "Unknown",
                'timestamp': timestamp
            })
        else:
            return jsonify(None)
        
    except Exception as e:
        print("Error fetching last attendance:", str(e))
        return jsonify({'error': str(e)}), 500

# ========== RUN APP ==========
if __name__ == '__main__':
    init_db()
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        ssl_context=('certs/192.168.1.34.pem', 'certs/192.168.1.34-key.pem')
    )