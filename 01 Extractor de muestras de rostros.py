# Librerias:
import cv2 
import os 

# ID:
id=0

# Ruta:
modelo='Video de Proto'
ruta_1="C:/Users/MY/OneDrive/Documentos/CURSOS AUTODIDACTAS/PYTHON/Python 3 Curso completo de cero a experto/EJERCICIOS/SESION 7 RECONOCIMIENTO FACIAL/Reconocimiento facial"+'/'+modelo
rutaCompleta = ruta_1+'/'+modelo

# Condicion
if not os.path.exists(rutaCompleta):
    os.makedirs(rutaCompleta)
    
# Captura de camara
# El 0 se puede cambiar por la ruta de un video para capturar los rostros que tiene ese video, de preferencia corto para no consumir muchos recursos
capturaCamara = cv2.VideoCapture('proto.mp4')
clasificadorImagenes=cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Deteccion de rostros
while True:
    respuesta,frame = capturaCamara.read()
    if respuesta==False:break
    grises=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    idCaptura=frame.copy()
    deteccionRostros = clasificadorImagenes.detectMultiScale(grises,1.3,5)

    # Dibujando rectangulo
    for(x,y,w,h) in deteccionRostros:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        # Obtener las coordenadas de la captura
        rostroCapturado = idCaptura[y:y+h,x:x+w]
        
        # Sintax(1)
        rostroCaptura=cv2.resize(rostroCapturado,(160,160),interpolation=cv2.INTER_CUBIC)
        # Sintax(2)
        cv2.imwrite(rutaCompleta+'imagen_{}.jpg'.format(id,),rostroCapturado)
        id=id+1
        
    cv2.imshow("Reconociendo rostros",frame)

    # Exp : Modificar para guardar solamente la cantidad necesaria
    if (id==351):
        break
    
# Resultados
capturaCamara.release()
cv2.destroyAllWindows()

# Comentarios :
# os  Libreria encargada para crear archivos y carpetas
# imutils: Reduccion de la calidad de la imagen
# Ruta: Creacion de la carpeta FotosRodrigo
# Condicion: se pregunta si existe, si no, crea la carpeta con el nombre de FotosRodrigo con el metodo mkdirs
# Sintax(1) cv.resize(src,dsize,INTERPOLATE): Recibe como parametro la imagen, y el tamaño que quieres, interpolacion se encarga de hacer lo mas nitita la imagen con un peso mas eficiente
# Sintax(2) cv.imwrite(´fileName,img) : que archivo quieres sobreescribir y cual imagen que se va a generar
# Exp: si llega mas de 351 imagenes, se detiene

# ERROR:



