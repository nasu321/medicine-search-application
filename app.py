from flask import Flask, request, jsonify
import cv2
import __main__
from segmentation import wound_segmentation
from pwat import evaluate_PWAT_score
import os
from PIL import Image
from model1 import WoundClassifier
from torchvision import transforms
import numpy as np
import torch
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 10  # Adjust according to your model
model = WoundClassifier(num_classes).to(device)
model.load_state_dict(torch.load("wound_classification.pth", map_location=device))
model.eval()

# Define preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # Create folder if it doesn't exist
class_names = ["Abrasion", "Bruise", "Burn", "Cut", 
                   "Diabetic Wound", "Laseration", "Normal", "Pressure Wound", "Surgical Wound", "Venous Wounds"]
def get_treatment_recommendation(pwat_score, predicted_class):
    """
    Get treatment recommendation based on PWAT score and wound class.

    Parameters
    ----------
    pwat_score : float
        The PWAT score of the wound.

    predicted_class : str
        The class of the wound (e.g., 'venous wounds', 'cut', 'burns', 'bruises', 'abrasions', 'diabetic wounds', 'normal', 'laseration', 'surgical wounds', 'pressure wounds').

    Returns
    -------
    str
        treat.
    """
    # Define treatment recommendations based on PWAT score and wound class
   
    # Determine the severity based on PWAT score
    if (pwat_score) < 10 and (predicted_class) == "Venous Wound":
        treat="The wound is mild, Keep the wound clean and dry"
    elif (pwat_score) < 20 and (predicted_class) == "Venous Wound":
        treat="The wound is moderate, Use compression bandages and consult a healthcare provider"
    elif (pwat_score) > 20 and (predicted_class) == "Venous Wound":
        treat="The wound is severe, Seek immediate medical attention. May require specialized wound care"
    elif (pwat_score) < 10 and (predicted_class) == "Cut":
        treat="The wound is mild, Clean the wound with water and apply an adhesive bandage"
    elif (pwat_score) < 20 and (predicted_class) == "Cut":
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Monitor for signs of infection"
    elif (pwat_score) > 20 and (predicted_class) == "Cut":
        treat="The wound is severe, Seek immediate medical attention. May require stitches"
    elif (pwat_score) < 10 and (predicted_class) == "Burn":
        treat="The wound is mild, Apply aloe vera gel and keep the wound clean and covered"
    elif (pwat_score) < 20 and (predicted_class) == "Burn":
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Seek medical advice"
    elif (pwat_score) > 20 and (predicted_class) == "Burn":
        treat="The wound is severe, Seek immediate medical attention. May require specialized burn care"
    elif (pwat_score) < 10 and (predicted_class) == "Bruises":
        treat="The wound is mild, Apply a cold compress to reduce swelling. Rest the affected area"
    elif (pwat_score) < 20 and (predicted_class) == "Bruises":
        treat="The wound is moderate, Monitor for signs of more serious injury. Consult a healthcare provider if necessary"
    elif (pwat_score) > 20 and (predicted_class) == "Bruises":
        treat="The wound is severe, Seek medical attention if there is significant pain or swelling"
    elif (pwat_score) < 10 and (predicted_class) == "Abrasions":
        treat="The wound is mild, Clean the wound with water and apply an adhesive bandage"
    elif (pwat_score) < 20 and (predicted_class) == "Abrasions":
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Monitor for signs of infection"
    elif (pwat_score) > 20 and (predicted_class) == "Abrasions":
        treat="The wound is severe, Seek medical attention if the wound is large or deep"
    elif (pwat_score) < 10 and (predicted_class) == "Diabetic Wound": 
        treat="The wound is mild, Keep the wound clean and dry. Monitor blood sugar levels"
    elif (pwat_score) < 20 and (predicted_class) == "Diabetic Wound":
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Consult a healthcare provider"
    elif (pwat_score) > 20 and (predicted_class) == "Diabetic Wound":
        treat="The wound is severe, Seek immediate medical attention. May require debridement and specialized care"
    elif (pwat_score) < 10 and (predicted_class) == "Laceration":
        treat="The wound is mild, Clean the wound with water and apply an adhesive bandage"
    elif (pwat_score) < 20 and (predicted_class) == "Laceration":    
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Monitor for signs of infection"
    elif (pwat_score) > 20 and (predicted_class) == "Laceration":
        treat="The wound is severe, Seek immediate medical attention. May require stitches"
    elif (pwat_score) < 10 and (predicted_class) == "Surgical Wound":
        treat="The wound is mild, Keep the wound clean and dry. Follow post-operative care instructions"
    elif (pwat_score) < 20 and (predicted_class) == "Surgical Wound":
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Consult a healthcare provider"
    elif (pwat_score) > 20 and (predicted_class) == "Surgical Wound":
        treat="The wound is severe, Seek immediate medical attention. May require specialized wound care"
    elif (pwat_score) < 10 and (predicted_class) == "Pressure Wound":
        treat="The wound is mild, Relieve pressure on the affected area. Keep the wound clean and dry"
    elif (pwat_score) < 20 and (predicted_class) == "Pressure Wound":
        treat="The wound is moderate, Use antibiotic ointment and cover with a sterile bandage. Consult a healthcare provider"
    elif (pwat_score) > 20 and (predicted_class) == "Pressure Wound":
        treat="The wound is severe, Seek immediate medical attention. May require debridement and specialized care"
    else:
        treat="No Treatments available"
    return treat
UPLOAD_FOLDER = "uploads"  # Folder to save images
os.makedirs(UPLOAD_FOLDER, exist_ok=True) 
   
@app.route('/analyze', methods=['POST'])
def analyze_wound():
    try:
       

        image_file = request.files['image']

        

        print(f"✅ Image received: {image_file.filename}")

        # Save the image
        image_path = os.path.join(UPLOAD_FOLDER, image_file.filename)
        image_file.save(image_path)
        print(f"✅ Image saved at: {image_path}")

        # Process the image with model (add debugging print statements)
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            predicted_class = torch.argmax(output, dim=1).item()

        wound_type = class_names[predicted_class]
        print(f"✅ Predicted Wound Type: {wound_type}")

        # Compute PWAT score
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = wound_segmentation(img=rgb, tol=0.5, verbose=True)
        pwat_score = evaluate_PWAT_score(img=rgb, mask=mask, verbose=True)

        treat = get_treatment_recommendation(pwat_score, wound_type)
        print(f"✅ Treatment Recommendation: {treat}")

        return jsonify({
            'wound_type': wound_type,
            'pwat_score': round(pwat_score, 3),
            'treatment': treat  # ✅ Fixed key name (previously `treat`)
        })

    except Exception as e:
        print(f"❌ ERROR in Flask API: {e}")
        return jsonify({'error': f"Internal server error: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)