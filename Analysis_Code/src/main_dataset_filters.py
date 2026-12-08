def get_main_participants(master):
    return {pid: p for pid, p in master.items() 
            if p['metadata']['session'] == 1 and not p['metadata']['noisy']}

def get_followup_participants(master):
    """
    Returns all sessions for participants who have a follow-up,
    i.e. any participant whose base_id appears more than once.
    """
    from collections import defaultdict
    
    base_id_map = defaultdict(dict)
    for pid, p in master.items():
        base_id = p['metadata']['base_id']
        base_id_map[base_id][pid] = p

    return {pid: p 
            for base_id, sessions in base_id_map.items() if len(sessions) > 1
            for pid, p in sessions.items()}

def get_outlier_participants(master):
    return {pid: p for pid, p in master.items() 
            if p['metadata']['noisy']}

def get_suspicious_participants(master):
    return {pid: p for pid, p in master.items()
            if p['metadata']['suspicious'] is True}

def get_naive_participants(master):
    return {pid: p for pid, p in master.items()
            if p['metadata']['suspicious'] is False}