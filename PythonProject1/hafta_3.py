import numpy as np

#1 0 ile 9 arasındaki tam sayıları içeren tek boyutlu numpy dizi
a = np.arange(10)
print(a)
#2 sadece sıfırlardan oluşan 3x4 boyutlarında matris
b = np.zeros((3,4))
print(b)
#3 sadece birlerden oluşan 2x3 matris
c = np.ones((2,3))
print(c)
#4 np.arange(12).reshape(3,4) dizinin boyutunu(shape), eleman sayısını ve kaç boyuta sahip oldugu(ndim)
d = np.arange(12).reshape(3,4)
print(d.shape) #(3,4)
print(d.size) #12
print(d.ndim) #2
#5 [10,20,30,40] listesini 64 bit tam sayı veri tipinde numpy dizisine dönüştürme
e = np.array([10,20,30,40], dtype=np.int64) #datatype belirtilerek dönüşüm yapılır
print(e)
#6 np.arange(20) içerisinde 5'ten büyük ve 15ten küçük olan elemanları yeni bir diziye atama
f = np.arange(20)
yeni_f = f[(f > 5) & (f < 15)]
print(yeni_f)
#7 a = np.array([1, 2, 3]) ve b = np.array([4, 5, 6]) dizileri
#8 iki dizinin toplamı ve çarpımını (eleman bazında) hesaplama
g = np.array([1, 2, 3])
h = np.array([4, 5, 6])
toplam = g + h
carpim = g * h
print("Toplam:", toplam)
print("Çarpım:", carpim)
#9 M= np.arange(1,26).reshape(5,5) matrisini oluştur
#10 ikinci satırını ([6,7,8,9,10]) ve üçüncü sütununu ([3,8,13,18,23]) seçme, ekrana yazdırma
M = np.arange(1,26).reshape(5,5)
ikinci_satir = M[1, :]
ucuncu_sutun = M[:, 2]
print("İkinci Satır:", ikinci_satir)
print("Üçüncü Sütun:", ucuncu_sutun)
#11 3x2 boyurunda rastgele sayılardan oluşan(integer olsun) matris oluştur ve transpozunu al
j = np.random.randint(0, 100, (3, 2))
j_transpoz = j.T
print("Orijinal Matris:\n", j)
print("Transpoz Matris:\n", j_transpoz)
#12 14)	dizi = np.array([1, 2, np.nan, 4, 5, np.nan, 7]) dizisindeki boş (NaN) eleman sayısını bulun.
dizi = np.array([1, 2, np.nan, 4, 5, np.nan, 7])
nan_sayisi = np.isnan(dizi).sum()
print(nan_sayisi)
#13 5x5 boyutlarında rastgele sayılardan olşan bir matris oluştur.
#tüm elemanlarının ortalamasını, en büyük değerini ve sütun bazındaki standart sapmalarını hesapla.
#axis = 0
k = np.random.randint(0, 100, (5, 5))
ortalama = k.mean()
en_buyuk = k.max()
sutun_sapma = k.std(axis=0)
print("ortalama = ", ortalama," en büyük = ", en_buyuk, " standart sapmalar = ", sutun_sapma)
#14  A = np.array([[1, 2], [3, 4]]) ve B = np.array([[5, 6], [7, 8]]) matrislerini oluşturun
#matris çarpımını(dot product) hesaplayın. skaler çarpımı değil
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
C_carpim = np.dot(A, B) # matris çarpımı için np.dot() kullanılır
print(C_carpim)
# 15 20)	5X5 boyutlarında rastgele bir matris oluşturun. Her bir sütununa,
# o sütunun ortalama değerini çıkararak veriyi merkezleyin(ortalama 0 olacak şekilde)
m = np.random.randint(0, 100, (5, 5))
sutun_ortalama = m.mean(axis=0)
merkezlenmis_m = m - sutun_ortalama
print("Orijinal Matris:\n", m)
print("Merkezlenmiş Matris:\n", merkezlenmis_m)
#16 22)	C = np.array([[4, 7], [2, 6]]) matrisini oluşturun, determinantını hesaplayın
C = np.array([[4, 7], [2, 6]])
determinant_C = np.linalg.det(C)
print(determinant_C)
#17 matrisin tersini(inverse) hesaplayın ve ters matris ile orijinal matrisi çarpıp
# birim matris elde edip edemediğinizi kontrol edin.
print(C)
C_ters = np.linalg.inv(C)
yeni_carpim = np.dot(C, C_ters)
birim_matris_beklenen = np.eye(2)
print(yeni_carpim) # birim matris elde edilmelidir
esit_mi = np.allclose(yeni_carpim, birim_matris_beklenen) # iki matrisin eşitliğini kontrol et
print("Elde edilen matris birim matrise eşit mi?", esit_mi)
#18	veri = np.array([1, 2, 1, 4, 5, 2, 7, 1]) dizisindeki benzersiz elemanları ve her bir elemanın kaç kez tekrarlandığını bulun.
veri = np.array([1, 2, 1, 4, 5, 2, 7, 1])
tekrar_etme_sayilari = np.unique(veri, return_counts=True) #benzersiz elemanları ve tekrar sayısını döner
print(tekrar_etme_sayilari)
#19 dizi = np.random.randn(100) (Normal dağılımdan 100 rastgele sayı) dizisini oluşturun.
Dizi = np.random.randn(100)
#dizideki tüm değerleri -2 ve 2 aralığına kırpın(clip) -2den küçük olanlar -2, 2den büyük olanlar 2 olsun
kirpilmis_dizi = np.clip(Dizi, -2, 2)
print(Dizi[:10]) #ilk 10 elemanı yazdır
print(kirpilmis_dizi [:10]) #ilk 10 elemanı yazdır
#20	v1 = np.array([1, 2, 3]) ve v2 = np.array([4, 5, 6]) vektörlerini oluşturun
# iki vektörüun nokta üürnünü(inner product) ve dış ürününü(outer product) hesaplayın
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
nokta_urun = np.dot(v1, v2) # inner product
dis_urun = np.outer(v1, v2) # outer product
print("Inner Product:", nokta_urun) #32
print("Outer Product:\n", dis_urun)

