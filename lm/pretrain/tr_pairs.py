"""Each pair of contexts flips which of two endings fits."""


def pairs():
    rows = []

    def add(tag, p, q, a, b):
        rows.append((tag, p, q, " " + a + ".", " " + b + "."))

    for stem, x, y in [
        ("sabah erkenden", "uyandım", "uyandın"),
        ("dün öğleden sonra", "geldim", "geldin"),
        ("bütün gece", "çalıştım", "çalıştın"),
        ("sınavdan önce", "heyecanlandım", "heyecanlandın"),
        ("bu filmi daha önce", "izledim", "izledin"),
        ("eve yürüyerek", "döndüm", "döndün"),
        ("treni son anda", "yakaladım", "yakaladın"),
        ("kapıyı dikkatle", "açtım", "açtın"),
        ("bardağı yanlışlıkla", "kırdım", "kırdın"),
        ("bu kitabı geçen yıl", "okudum", "okudun"),
        ("ilk defa uçağa", "bindim", "bindin"),
        ("bu sabah çok", "üşüdüm", "üşüdün"),
    ]:
        add("Kişi uyumu", "Ben " + stem, "Sen " + stem, x, y)
        z = "mahalledeki büyük şenliğin ardından, komşuların bahçede bir araya geldiği sırada, "
        add(
            "Uzun mesafede kişi uyumu",
            "Ben " + z + "sonunda",
            "Sen " + z + "sonunda",
            x,
            y,
        )
    for a, b in [
        ("kitabım", "kitabın"),
        ("evim", "evin"),
        ("kalemim", "kalemin"),
        ("arabam", "araban"),
        ("çantam", "çantan"),
        ("kedim", "kedin"),
        ("kardeşim", "kardeşin"),
        ("bisikletim", "bisikletin"),
        ("telefonum", "telefonun"),
        ("sıram", "sıran"),
        ("öğretmenim", "öğretmenin"),
        ("masam", "masan"),
    ]:
        add("İyelik", "Bu benim", "Bu senin", a, b)
    for a, b in [
        ("okula", "okuldan"),
        ("eve", "evden"),
        ("parka", "parktan"),
        ("köye", "köyden"),
        ("ofise", "ofisten"),
        ("hastaneye", "hastaneden"),
        ("sahile", "sahilden"),
        ("bahçeye", "bahçeden"),
        ("markete", "marketten"),
        ("şehre", "şehirden"),
        ("odaya", "odadan"),
        ("kütüphaneye", "kütüphaneden"),
    ]:
        add(
            "Hâl eki",
            "Sabah erkenden " + a,
            "Sabah erkenden " + b,
            "vardık",
            "ayrıldık",
        )
    for a, b in [
        ("kırmızı", "mavi"),
        ("siyah", "beyaz"),
        ("yeşil", "sarı"),
        ("mor", "turuncu"),
        ("pembe", "gri"),
        ("lacivert", "bordo"),
        ("sarı", "mor"),
        ("mavi", "yeşil"),
        ("beyaz", "kırmızı"),
        ("turuncu", "siyah"),
        ("gri", "lacivert"),
        ("bordo", "pembe"),
    ]:

        def prompt(x, y):
            return f"Ece'nin kalemi {x}, Can'ın kalemi {y} renkteydi. Ece'nin kaleminin rengi"

        add("Bağlamda renk takibi", prompt(a, b), prompt(b, a), a, b)
    for a, b, x, y in [
        ("Türkiye", "Fransa", "Ankara", "Paris"),
        ("İtalya", "Almanya", "Roma", "Berlin"),
        ("Japonya", "İspanya", "Tokyo", "Madrid"),
        ("Yunanistan", "Portekiz", "Atina", "Lizbon"),
        ("Avusturya", "Macaristan", "Viyana", "Budapeşte"),
        ("Rusya", "İngiltere", "Moskova", "Londra"),
        ("Çin", "Hindistan", "Pekin", "Yeni Delhi"),
        ("Mısır", "İran", "Kahire", "Tahran"),
        ("Azerbaycan", "Gürcistan", "Bakü", "Tiflis"),
        ("Norveç", "İsveç", "Oslo", "Stockholm"),
        ("Danimarka", "Finlandiya", "Kopenhag", "Helsinki"),
        ("Belçika", "Polonya", "Brüksel", "Varşova"),
    ]:
        add("Başkent", "Ülke: " + a + ". Başkent:", "Ülke: " + b + ". Başkent:", x, y)
    return rows
