import json

# Read the file
with open('employees.json', 'r', encoding='utf-8') as f:
    employees = json.load(f)

# Add on_call field to all employees
for emp in employees:
    if 'on_call' not in emp:
        # Set Carlos Mendes and David Paduretu as on-call for demo
        if emp['name'] in ['Carlos Mendes', 'David Paduretu']:
            emp['on_call'] = True
        else:
            emp['on_call'] = False

# Write back
with open('employees.json', 'w', encoding='utf-8') as f:
    json.dump(employees, f, indent=2, ensure_ascii=False)

print('Added on_call field to all employees')
for emp in employees:
    status = "🔴 ON-CALL" if emp.get('on_call', False) else "off"
    print(f"  {emp['name']}: {status}")
