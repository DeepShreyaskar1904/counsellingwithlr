# from django.urls import path,include
# from .views import *
# urlpatterns = [
#
#     path('', register),
#     path('index',home),
#     # path('success/',success),
#     path('dashboard/',dashboard),
#     path('model/',recommend_view),
#     # path('result/',)
# ]

from django.urls import path
from .views import home, register, dashboard, recommend_view

urlpatterns = [
    path('', register, name='register'),     # register page
    path('index/', home, name='index'),      # login page
    path('dashboard/', dashboard, name='dashboard'),
    path('model/', recommend_view, name='model'),
]
