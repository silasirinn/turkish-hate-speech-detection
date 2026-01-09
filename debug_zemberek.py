
try:
    import jpype
    from zemberek import TurkishMorphology
    print("Imports successful")
    
    if not jpype.isJVMStarted():
        try:
            jpype.startJVM(classpath=[])
            print("JVM started")
        except Exception as e:
            print(f"JVM Error: {e}")
            
    try:
        morphology = TurkishMorphology.create_with_defaults()
        print("Morphology created")
    except Exception as e:
        print(f"Morphology Error: {e}")

except Exception as e:
    print(f"Import/Setup Error: {e}")
