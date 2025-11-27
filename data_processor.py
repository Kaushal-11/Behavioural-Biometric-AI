import os
import zipfile
import pandas as pd
import numpy as np
import pickle
from typing import Dict, List, Optional


class HMOGDataProcessor:    
    def __init__(self, data_directory: str):
        self.data_directory = data_directory
        self.users_data = {}
        self.tap_events = {}
        self.hmog_features = {}
        self.tap_features = {}
        self.keystroke_features = {}
        
    def save_processed_data(self, output_path: str):        
        data_to_save = {
            'users_data': self.users_data,
            'tap_events': self.tap_events,
            'hmog_features': self.hmog_features,
            'keystroke_features': self.keystroke_features
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(data_to_save, f)
        print(f"Saved processed data to {output_path}")
    
    def load_processed_data(self, input_path: str):
        """Load previously processed data"""
        try:
            with open(input_path, 'rb') as f:
                data = pickle.load(f)
            
            self.users_data = data['users_data']
            self.tap_events = data['tap_events']
            self.hmog_features = data['hmog_features']
            self.keystroke_features = data['keystroke_features']
            print(f"Loaded processed data from {input_path}")
            return True
        except Exception as e:
            print(f"Error loading processed data: {e}")
            return False
        
    def extract_all_users(self):        
        print("Extracting data from all users...")
        
        public_dataset_path = os.path.join(self.data_directory, "public_dataset")
        if not os.path.exists(public_dataset_path):
            raise FileNotFoundError(f"public_dataset directory not found in {self.data_directory}")
        
        user_files = [f for f in os.listdir(public_dataset_path) if f.endswith('.zip')]
        total_users = len(user_files)
        print(f"Found {total_users} user zip files")
        
        for i, user_file in enumerate(user_files, 1):
            if user_file.endswith('.zip'):
                user_id = user_file.replace('.zip', '')
                user_path = os.path.join(public_dataset_path, user_file)
                
                try:
                    print(f"\nProcessing user {i}/{total_users}: {user_id}")
                    self.users_data[user_id] = self._extract_user_data(user_path)
                    print(f"Extracted data for user {user_id}")
                except Exception as e:
                    print(f"Error extracting user {user_id}: {e}")
                    continue
                    
        print(f"\nSuccessfully extracted data for {len(self.users_data)}/{total_users} users")
    
    def _extract_user_data(self, zip_path: str) -> Dict:        
        user_data = {}
                
        COLUMN_NAMES = {
            'Activity.csv': [
                'ID', 'SubjectID', 'Session_number', 'Start_time', 'End_time',
                'Relative_Start_time', 'Relative_End_time', 'Gesture_scenario', 'TaskID', 'ContentID'
            ],
            'Accelerometer.csv': [
                'Systime', 'EventTime', 'ActivityID', 'X', 'Y', 'Z', 'Phone_orientation'
            ],
            'Gyroscope.csv': [
                'Systime', 'EventTime', 'ActivityID', 'X', 'Y', 'Z', 'Phone_orientation'
            ],
            'Magnetometer.csv': [
                'Systime', 'EventTime', 'ActivityID', 'X', 'Y', 'Z', 'Phone_orientation'
            ],
            'TouchEvent.csv': [
                'Systime', 'EventTime', 'ActivityID', 'Pointer_count', 'PointerID',
                'ActionID', 'X', 'Y', 'Pressure', 'Contact_size', 'Phone_orientation'
            ],
            'KeyPressEvent.csv': [
                'Systime', 'PressTime', 'PressType', 'ActivityID', 'KeyID', 'Phone_orientation'
            ],
            'OneFingerTouchEvent.csv': [
                'Systime', 'PressTime', 'ActivityID', 'TapID', 'Tap_type', 'Action_type',
                'X', 'Y', 'Pressure', 'Contact_size', 'Phone_orientation'
            ],
            'PinchEvent.csv': [
                'Systime', 'PressTime', 'ActivityID', 'EventType', 'PinchID', 'Time_delta',
                'Focus_X', 'Focus_Y', 'Span', 'Span_X', 'Span_Y', 'ScaleFactor', 'Phone_orientation'
            ],
            'ScrollEvent.csv': [
                'Systime', 'BeginTime', 'CurrentTime', 'ActivityID', 'ScrollID',
                'Start_action_type', 'Start_X', 'Start_Y', 'Start_pressure', 'Start_size',
                'Current_action_type', 'Current_X', 'Current_Y', 'Current_pressure',
                'Current_size', 'Distance_X', 'Distance_Y', 'Phone_orientation'
            ],
            'StrokeEvent.csv': [
                'Systime', 'Begin_time', 'End_time', 'ActivityID', 'Start_action_type',
                'Start_X', 'Start_Y', 'Start_pressure', 'Start_size', 'End_action_type',
                'End_X', 'End_Y', 'End_pressure', 'End_size', 'Speed_X', 'Speed_Y',
                'Phone_orientation'
            ]
        }

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            sessions = [name for name in zip_ref.namelist() 
                    if name.count('_') >= 2 and name.endswith('/')]
            
            print(f"  Found {len(sessions)} sessions")
            
            for session in sessions:
                session_name = os.path.basename(session[:-1]) 
                session_data = {}
                                
                expected_files = [
                    'Activity.csv', 'Accelerometer.csv', 'Gyroscope.csv', 
                    'Magnetometer.csv', 'TouchEvent.csv', 'OneFingerTouchEvent.csv',
                    'KeyPressEvent.csv', 'ScrollEvent.csv', 'StrokeEvent.csv'
                ]
                                
                for file_name in expected_files:
                    file_path = f"{session}{file_name}"
                    if file_path in zip_ref.namelist():
                        try:
                            with zip_ref.open(file_path) as csv_file:
                                first_line = csv_file.readline().decode('utf-8').strip()
                                if not first_line:
                                    continue
                                    
                                csv_file.seek(0)
                                columns = COLUMN_NAMES.get(file_name, None)
                                
                                if columns:
                                    try:
                                        df = pd.read_csv(csv_file, header=None, names=columns, engine='python')
                                    except pd.errors.ParserError as e:
                                        print(f"  Error parsing {file_path}: {e}")
                                        continue
                                    
                                    if not df.empty:
                                        session_data[file_name.replace('.csv', '')] = df
                                else:
                                    print(f"  No column definitions for {file_name}")
                        except Exception as e:
                            print(f"  Error loading {file_path}: {e}")
                            continue
                
                if session_data:
                    user_data[session_name] = session_data
                    print(f"    Loaded {len(session_data)} files from {session_name}")
                else:
                    print(f"    No data loaded from {session_name}")
                
        return user_data

    def identify_tap_events(self):
        """Identify tap events from TouchEvent data"""
        print("Identifying tap events...")
        
        for user_id, user_sessions in self.users_data.items():
            user_taps = {}
            
            for session_name, session_data in user_sessions.items():
                if 'TouchEvent' in session_data:
                    touch_df = session_data['TouchEvent']
                    taps = self._extract_taps_from_touch(touch_df)
                    if len(taps) > 0:
                        user_taps[session_name] = taps
                        
            self.tap_events[user_id] = user_taps
            
        print(f"Identified tap events for {len(self.tap_events)} users")
    
    def _extract_taps_from_touch(self, touch_df: pd.DataFrame) -> List[Dict]:
        """Extract individual tap events from TouchEvent data"""
        taps = []
        
        required_cols = ['Systime', 'ActionID', 'PointerID', 'X', 'Y']
        if not all(col in touch_df.columns for col in required_cols):
            return taps
        
        touch_df['Systime'] = pd.to_numeric(touch_df['Systime'], errors='coerce')
        touch_df = touch_df[~pd.isna(touch_df['Systime'])]
        
        for activity_id in touch_df['ActivityID'].unique():
            activity_touches = touch_df[touch_df['ActivityID'] == activity_id].copy()
            activity_touches = activity_touches.sort_values('Systime')
            
            i = 0
            while i < len(activity_touches) - 1:
                current_touch = activity_touches.iloc[i]
                
                if current_touch['ActionID'] in [0, 5]:
                    for j in range(i + 1, min(i + 10, len(activity_touches))):
                        next_touch = activity_touches.iloc[j]
                        if (next_touch['ActionID'] in [1, 6] and 
                            next_touch['PointerID'] == current_touch['PointerID']):
                            
                            tap = {
                                'start_time': current_touch['Systime'],
                                'end_time': next_touch['Systime'],
                                'duration': next_touch['EventTime'] - current_touch['EventTime'],
                                'start_x': current_touch['X'],
                                'start_y': current_touch['Y'],
                                'end_x': next_touch['X'],
                                'end_y': next_touch['Y'],
                                'start_pressure': current_touch['Pressure'],
                                'end_pressure': next_touch['Pressure'],
                                'start_contact_size': current_touch['Contact_size'],
                                'end_contact_size': next_touch['Contact_size'],
                                'activity_id': activity_id
                            }
                            taps.append(tap)
                            i = j
                            break
                    else:
                        i += 1
                else:
                    i += 1
                    
        return taps