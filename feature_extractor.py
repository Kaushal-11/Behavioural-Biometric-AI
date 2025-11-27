import pandas as pd
import numpy as np
from typing import Dict, List, Optional


class HMOGFeatureExtractor:
    """Extract HMOG features from sensor data and tap events"""
    
    def __init__(self):
        pass
    
    def extract_hmog_features(self, users_data: Dict, tap_events: Dict) -> Dict:
        """Extract HMOG features with progress tracking"""
        print("Extracting HMOG features...")
        hmog_features = {}
        total_users = len(tap_events)
        
        for user_idx, (user_id, user_taps) in enumerate(tap_events.items(), 1):
            user_hmog = {}
            total_sessions = len(user_taps)
            
            print(f"\nProcessing user {user_idx}/{total_users}: {user_id}")
            
            for session_idx, (session_name, taps) in enumerate(user_taps.items(), 1):
                session_data = users_data[user_id][session_name]
                session_hmog = []
                
                chunk_size = 100
                for i in range(0, len(taps), chunk_size):
                    chunk = taps[i:i+chunk_size]
                    for tap in chunk:
                        features = self._compute_tap_hmog_features(
                            tap, 
                            session_data.get('Accelerometer', pd.DataFrame()),
                            session_data.get('Gyroscope', pd.DataFrame()),
                            session_data.get('Magnetometer', pd.DataFrame())
                        )
                        if features:
                            session_hmog.append(features)
                    
                    print(f"  Session {session_idx}/{total_sessions}: "
                        f"Processed {min(i+chunk_size, len(taps))}/{len(taps)} taps", end='\r')
                
                if session_hmog:
                    user_hmog[session_name] = session_hmog
            
            hmog_features[user_id] = user_hmog
            print(f"\nCompleted user {user_idx}/{total_users}")
        
        print(f"\nExtracted HMOG features for {len(hmog_features)} users")
        return hmog_features
    
    def _compute_tap_hmog_features(self, tap: Dict, accel_df: pd.DataFrame, 
                                  gyro_df: pd.DataFrame, mag_df: Optional[pd.DataFrame]) -> Optional[Dict]:
        """Compute HMOG features for a single tap"""
        features = {}
        try:
            start_time = pd.to_numeric(tap['start_time'], errors='coerce', downcast='float')
            end_time = pd.to_numeric(tap['end_time'], errors='coerce', downcast='float')
            
            if pd.isna(start_time) or pd.isna(end_time):
                return None
                
            pre_tap_start = start_time - 100
            post_tap_end = end_time + 200
            
            accel_df['Systime'] = pd.to_numeric(accel_df['Systime'], errors='coerce', downcast='float')
            gyro_df['Systime'] = pd.to_numeric(gyro_df['Systime'], errors='coerce', downcast='float')
            
            accel_df = accel_df[~pd.isna(accel_df['Systime'])]
            gyro_df = gyro_df[~pd.isna(gyro_df['Systime'])]
            
            accel_during = accel_df[(accel_df['Systime'] >= start_time) & 
                                (accel_df['Systime'] <= end_time)]
            accel_before = accel_df[(accel_df['Systime'] >= pre_tap_start) & 
                                (accel_df['Systime'] < start_time)]
            accel_after = accel_df[(accel_df['Systime'] > end_time) & 
                                (accel_df['Systime'] <= post_tap_end)]
            
            gyro_during = gyro_df[(gyro_df['Systime'] >= start_time) & 
                                (gyro_df['Systime'] <= end_time)]
            gyro_before = gyro_df[(gyro_df['Systime'] >= pre_tap_start) & 
                                (gyro_df['Systime'] < start_time)]
            gyro_after = gyro_df[(gyro_df['Systime'] > end_time) & 
                                (gyro_df['Systime'] <= post_tap_end)]
            
            if len(accel_during) == 0 or len(gyro_during) == 0:
                return None
            
            for sensor_name, during_df, before_df, after_df in [
                ('accel', accel_during, accel_before, accel_after),
                ('gyro', gyro_during, gyro_before, gyro_after)
            ]:
                for axis in ['X', 'Y', 'Z']:
                    if axis in during_df.columns:
                        features[f'{sensor_name}_{axis}_mean_during'] = during_df[axis].mean()
                        features[f'{sensor_name}_{axis}_std_during'] = during_df[axis].std()
                        
                        if len(before_df) > 0 and len(after_df) > 0:
                            avg_before = before_df[axis].mean()
                            avg_after = after_df[axis].mean()
                            max_during = during_df[axis].max()
                            
                            features[f'{sensor_name}_{axis}_diff_before_after'] = avg_after - avg_before
                            features[f'{sensor_name}_{axis}_net_change'] = during_df[axis].mean() - avg_before
                            features[f'{sensor_name}_{axis}_max_change'] = max_during - avg_before
                        
                        if len(after_df) > 0:
                            features[f'{sensor_name}_{axis}_stability_time'] = after_df[axis].std()
                            
                if all(col in during_df.columns for col in ['X', 'Y', 'Z']):
                    magnitude = np.sqrt(during_df['X']**2 + during_df['Y']**2 + during_df['Z']**2)
                    features[f'{sensor_name}_magnitude_mean'] = magnitude.mean()
                    features[f'{sensor_name}_magnitude_std'] = magnitude.std()
            
            features.update({
                'tap_duration': tap['duration'],
                'tap_distance': np.sqrt((tap['end_x'] - tap['start_x'])**2 + 
                                    (tap['end_y'] - tap['start_y'])**2),
                'start_pressure': tap['start_pressure'],
                'end_pressure': tap['end_pressure'],
                'pressure_change': tap['end_pressure'] - tap['start_pressure'],
                'start_contact_size': tap['start_contact_size'],
                'end_contact_size': tap['end_contact_size'],
                'contact_size_change': tap['end_contact_size'] - tap['start_contact_size']
            })
            
        except Exception as e:
            print(f"Error processing tap features: {e}")
            return None    
        
        return features


class KeystrokeFeatureExtractor:
    """Extract keystroke dynamics features"""
    
    def __init__(self):
        pass
    
    def extract_keystroke_features(self, users_data: Dict) -> Dict:
        """Extract keystroke dynamics features"""
        print("Extracting keystroke features...")
        keystroke_features = {}
        
        for user_id, user_sessions in users_data.items():
            user_keystroke = {}
            
            for session_name, session_data in user_sessions.items():
                if 'KeyPressEvent' in session_data:
                    keypress_df = session_data['KeyPressEvent']
                    if not keypress_df.empty:
                        features = self._compute_keystroke_features(keypress_df)
                        if features:
                            user_keystroke[session_name] = features
                            
            keystroke_features[user_id] = user_keystroke
            
        print(f"Extracted keystroke features for {len(keystroke_features)} users")
        return keystroke_features
    
    def _compute_keystroke_features(self, keypress_df: pd.DataFrame) -> List[Dict]:
        """Compute keystroke dynamics features"""
        features = []
        
        keypress_df = keypress_df.sort_values('Systime')
        
        for activity_id in keypress_df['ActivityID'].unique():
            activity_keys = keypress_df[keypress_df['ActivityID'] == activity_id]
            
            key_holds = {}
            digraphs = []
            
            i = 0
            while i < len(activity_keys) - 1:
                current_key = activity_keys.iloc[i]
                
                if current_key['PressType'] == 0:
                    key_id = current_key['KeyID']
                    down_time = current_key['PressTime']
                    
                    for j in range(i + 1, min(i + 5, len(activity_keys))):
                        next_key = activity_keys.iloc[j]
                        if (next_key['KeyID'] == key_id and 
                            next_key['PressType'] == 1):
                            
                            hold_time = next_key['PressTime'] - down_time
                            key_holds[key_id] = key_holds.get(key_id, []) + [hold_time]
                            
                            for k in range(j + 1, min(j + 5, len(activity_keys))):
                                next_down = activity_keys.iloc[k]
                                if next_down['PressType'] == 0:
                                    digraph_time = next_down['PressTime'] - down_time
                                    digraphs.append({
                                        'from_key': key_id,
                                        'to_key': next_down['KeyID'],
                                        'latency': digraph_time
                                    })
                                    break
                            break
                i += 1
            
            feature_vector = {
                'activity_id': activity_id,
                'key_holds': key_holds,
                'digraphs': digraphs,
                'total_keys': len(key_holds),
                'avg_hold_time': np.mean([np.mean(times) for times in key_holds.values()]) if key_holds else 0,
                'avg_digraph_time': np.mean([d['latency'] for d in digraphs]) if digraphs else 0
            }
            
            features.append(feature_vector)
            
        return features