#Librerias
import cv2 as cv
import numpy as np
import os
from time import time # permite ver el tiempo que se tarda una funcion

# Ruta actual donde se encuentra el analisis de las 350 fotos
dataRuta ='C:/Users/MY/OneDrive/Documentos/CURSOS AUTODIDACTAS/PYTHON/Python 3 Curso completo de cero a experto/EJERCICIOS/SESION 7 RECONOCIMIENTO FACIAL/Reconocimiento facial/Data'

# (1) Listar el contenido 
listData=os.listdir(dataRuta)

# Etiquetar cada ID
ids =[]
rostroData=[]
id=0
tiempoInicial=time()

# Recorrer toda la informacion
for fila in listData:
    rutaCompleta=dataRuta+'/'+fila
    print("Iniciando lectura...")
    for archivo in os.listdir(rutaCompleta):
# (2)      
        print("Imagenes leyendo",fila+'/'+archivo)   
        ids.append(id)
# (3) Grises
        rostroData.append(cv.imread(rutaCompleta+'/'+archivo,0))   

    id=id+1
    # Tiempo de ejecucion
    tiempoFinalLectura=time()
    tiempoTotalLectura=tiempoFinalLectura-tiempoInicial
    print("Tiempo total de lectura:",tiempoTotalLectura)

#(4) Modelos de entrenamiento
entrenamientoModelo1_EigenFaceRecognizer=cv.face.EigenFaceRecognizer_create()
print("Iniciando el entrenamiento...espere")
entrenamientoModelo1_EigenFaceRecognizer.train(rostroData,np.array(ids))

tiempoFinalEntrenamiento=time()
tiempoTotalEntrenamiento=tiempoFinalEntrenamiento-tiempoTotalLectura
print("Tiempo de entrenamiento total",tiempoTotalEntrenamiento)

# (5) Archivo XML
entrenamientoModelo1_EigenFaceRecognizer.write('EntrenamientoEigenFaceRecognizer.xml')
print("Entrenamiento concluido")


# Resultados:
# print("CONTENIDO DE LA CARPETA DATA \n",listData)
#Comentarios:
# Numpy: Se trabajara con matrices
#(1) Listar el contenido : Este metodo sirve para poder imprimir en consola que directorios o carpetas contiene la ruta a analizar, devuelve el nombre de todas las carpetas existentes
#(2) Colocara la etiqueta a cada ID con la funcion labels
#(3) Convierte a grises con el 0, primero lee la imagen de la ruta completa para luego convertirlo a grises con el numero 0
#(4) Proceso del entrenamiento
#(5) Los datos del entrenamiento que salga del modelo Eigen se guardaran en una carpeta con su mismo nombre, ese archivo estara entrenado
#
#
#
#


