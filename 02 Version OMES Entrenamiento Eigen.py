
import cv2
import os
import numpy as np

#Cambia a la ruta donde hayas almacenado Data
dataPath = 'C:/Users/MY/OneDrive/Documentos/CURSOS AUTODIDACTAS/PYTHON/Python 3 Curso completo de cero a experto/EJERCICIOS/SESION 7 RECONOCIMIENTO FACIAL/Reconocimiento facial/Data'

peopleList = os.listdir(dataPath)
print('Lista de personas: ', peopleList)

labels = []
facesData = []
label = 0

for nameDir in peopleList:
	personPath = dataPath + '/' + nameDir
	print('Leyendo las imágenes')

	for fileName in os.listdir(personPath):
		print('Rostros: ', nameDir + '/' + fileName)
		labels.append(label)
		facesData.append(cv2.imread(personPath+'/'+fileName,0))
		#image = cv2.imread(personPath+'/'+fileName,0)
		#cv2.imshow('image',image)
		#cv2.waitKey(10)
	label = label + 1
#Permite diferenciar por numeros como 0,1,2,etc a los archivos
#print('labels= ',labels)
#print('Número de etiquetas 0: ',np.count_nonzero(np.array(labels)==0))
#print('Número de etiquetas 1: ',np.count_nonzero(np.array(labels)==1))

# Métodos para entrenar el reconocedor : Cuenta con 3 metodos
#face_recognizer = cv2.face.EigenFaceRecognizer_create()
#face_recognizer = cv2.face.FisherFaceRecognizer_create()
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

# Entrenando el reconocedor de rostros
print("Entrenando...")
face_recognizer.train(facesData, np.array(labels))

# Almacenando el modelo obtenido: Cuenta con 3 tipos de archivos con su modelo
#Eface_recognizer.write('modeloEigenFace.xml')
#Eface_recognizer.write('modeloFisherFace.xml')
face_recognizer.write('modeloLBPHFace.xml')
print("Modelo almacenado...")
