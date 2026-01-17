#Librerias:
import cv2 as cv
import os

#Ruta
#Cambia a la ruta donde hayas almacenado la Data de los rostros obtenidos
dataPath = 'C:/Users/MY/OneDrive/Documentos/CURSOS AUTODIDACTAS/PYTHON/Python 3 Curso completo de cero a experto/EJERCICIOS/SESION 7 RECONOCIMIENTO FACIAL/Reconocimiento facial/Data' 
peopleList = os.listdir(dataPath)
print('Lista de personas: ', peopleList)

#Entrenamiento:
face_recognizer=cv.face.LBPHFaceRecognizer_create()
face_recognizer.read('modeloLBPHFace.xml') # Colocar el nombre del archivo entrenado XML
ruidos=cv.CascadeClassifier('C:/Users/MY/OneDrive/Documentos/CURSOS AUTODIDACTAS\PYTHON/Python 3 Curso completo de cero a experto\MATERIALES\Seccion #7 IA/modelo de entrenamiento/opencv-4.x/data/haarcascades/haarcascade_frontalface_default.xml')
camara=cv.VideoCapture(0)                # La entrada sera una camara, puede ser un video. Para comparar

while True:
    none,captura=camara.read()
    grises=cv.cvtColor(captura,cv.COLOR_BGR2GRAY)
    idCaptura=grises.copy()
    cara=ruidos.detectMultiScale(grises,1.3,5 )
    
    for(x,y,w,h) in cara:
        rostroCapturado=idCaptura[y:y+h,x:x+w] # Colocar bien las variables, error de funcionamiento
        rostroCapturado=cv.resize(rostroCapturado,(160,160),interpolation=cv.INTER_CUBIC)
        resultado=face_recognizer.predict(rostroCapturado)
        cv.putText(captura,'{}'.format(resultado),(x,y-5),1,1.3,(0,255,0),1,cv.LINE_AA)

        # Identificar que persona es la que mira la camara
        if resultado[1]<9000:
            cv.putText(captura,'{}'.format(peopleList[resultado[0]]),(x,y-20),2,1.3,(0,255,0),1,cv.LINE_AA)
            cv.rectangle(captura,(x,y),(x+w,y+h),(0,255,0),2)
        else:
            cv.putText(captura,"No encontrado",(x,y-20),2,1.3,(0,255,0),1,cv.LINE_AA)
            cv.rectangle(captura,(x,y),(x+w,y+h),(0,255,0),2)

    cv.imshow("Resultado",captura)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
camara.release()
cv.destroyAllWindows()

