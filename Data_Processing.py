import csv 
from pathlib import Path 
from collections import defaultdict
import shutil
import os 
import pandas as pd

def Data_Cleaning_Provided():
    Folder=list(Path("Dataset/Provided").iterdir())
    for file in Folder:
        
        if file.stem=='circuits':
            new_file = file.with_name(file.stem + '(cleaned)' + file.suffix)
            df=pd.read_csv(file)
            selection=df[['circuitId', 'name', 'alt']]
            selection.to_csv(Path("Dataset/Processed") /new_file.name, index=False)

        elif file.stem=='constructor_results':
             
             new_file = file.with_name(file.stem + '(cleaned)' + file.suffix)
             df=pd.read_csv(file)
             selection=df[['raceId', 'constructorId', 'points']]
             selection.to_csv(Path("Dataset/Processed") /new_file.name, index=False)
        
        elif file.stem=='constructor_standings':
             new_file = file.with_name(file.stem + '(cleaned)' + file.suffix)
             df=pd.read_csv(file)
             selection=df[['raceId','position']]
             selection.to_csv(Path("Dataset/Processed") /new_file.name, index=False)





        
        elif file.stem=='constructors':           
             new_file = file.with_name(file.stem + '(cleaned)' + file.suffix)
             df=pd.read_csv(file)
             selection=df[['constructorRef']]
             selection.to_csv(Path("Dataset/Processed") /new_file.name, index=False)




        
        elif file.stem=='driver_standings':
            shutil.move(file,"Dataset/Exclusion") 

         
        elif file.stem=='drivers':
            shutil.move(file,"Dataset/Exclusion") 
        
        elif file.stem=='lap_times':
            shutil.move(file,"Dataset/Exclusion")  

        
        elif file.stem=='pit_stops': 
            new_file = file.with_name(file.stem + '(cleaned)' + file.suffix)
            df=pd.read_csv(file)
            df_2=pd.read_csv('Dataset/Provided/results.csv')
            selection=df[['raceId','driverId','lap','milliseconds']]
            selection_2=df_2[['raceId','driverId','constructorId']]
            print('loaded')
            combination=pd.merge(selection,selection_2,on=['raceId','driverId'],how='left')
            combination=combination.drop(columns=['driverId'])
            print('merge completed:',len(combination))
            output_path = Path("Dataset/Processed") / new_file.name
            print('Save to:',output_path.resolve())

            combination.to_csv(output_path, index=False)
            print("Operation completed.")
              

                 
        elif file.stem=='qualifying':
            shutil.move(file,"Dataset/Exclusion")
               
        elif file.stem=='races':
            shutil.move(file,"Dataset/Exclusion")
           
        elif file.stem=='results':
            shutil.move(file,"Dataset/Exclusion") 
                 
        elif file.stem=='seasons':
            shutil.move(file,"Dataset/Exclusion")
        
        elif file.stem=='sprint_results':
            shutil.move(file,"Dataset/Exclusion")
           
        elif file.stem=='status':
            shutil.move(file,"Dataset/Exclusion")

def RandomForestRegressor_Data_Preparation():
 data_file = 'DataForRandomForest.csv'
 df_1=pd.read_csv('Dataset/Processed/constructor_results(cleaned).csv')
 df_2=pd.read_csv('Dataset/Provided/constructor_standings.csv')
 df_3=pd.read_csv('Dataset/Processed/pit_stops(cleaned).csv')
 selection_1=df_1.copy()
 selection_2= df_2[['raceId','constructorId','position']]
 selection_3= df_3.copy()
 combination=pd.merge(selection_1,selection_2, on=['constructorId','raceId'],how='inner')
 combination=pd.merge(combination,selection_3, on=['constructorId','raceId'],how='inner')
 data_path=Path("Dataset/Processed") / data_file
 combination.to_csv(data_path, index=False)




